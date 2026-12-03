"""Select the corpus from exact token sequences recorded by a teacher adapter."""

import json
import re
from collections import Counter
from contextlib import ExitStack

from quotas import QuotaError, choose_events
from sources import digest, function_calls, tools_by_name
from stage import SPLITS, jsonl, put, read_recipe, sha, verify_stage, write_json


def read_profile(path, max_length):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("teacher profile must be a JSON object")
    for field in ("target_id", "tokenizer_id", "runtime", "reasoning_mode"):
        if not isinstance(profile.get(field), str) or not profile[field].strip():
            raise ValueError(f"teacher profile requires {field}")
    for field in ("target_revision", "tokenizer_revision"):
        if not isinstance(profile.get(field), str) or not re.fullmatch(
            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", profile[field]
        ):
            raise ValueError(f"teacher profile requires an immutable {field}")
    if not isinstance(profile.get("template_sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", profile["template_sha256"]
    ):
        raise ValueError("teacher profile requires template_sha256")
    if (
        type(profile.get("context_limit")) is not int
        or profile["context_limit"] < max_length
    ):
        raise ValueError(
            f"teacher context must support {max_length} tokens for the v2 recipe"
        )
    if type(profile.get("vocab_size")) is not int or profile["vocab_size"] < 1:
        raise ValueError("teacher profile requires a positive vocab_size")
    if (
        not isinstance(profile.get("decode_settings"), dict)
        or not profile["decode_settings"]
    ):
        raise ValueError("teacher profile requires decode_settings")
    return {
        field: profile[field]
        for field in (
            "target_id",
            "target_revision",
            "tokenizer_id",
            "tokenizer_revision",
            "runtime",
            "reasoning_mode",
            "template_sha256",
            "context_limit",
            "vocab_size",
        )
    }


def assistant_message(value, finish):
    if not isinstance(value, dict) or value.get("role") != "assistant":
        raise ValueError("teacher result must contain an assistant message")
    if set(value) - {"role", "content", "tool_calls", "reasoning_content"}:
        raise ValueError("unsupported assistant message fields")
    content = value.get("content")
    calls = function_calls(value["tool_calls"]) if value.get("tool_calls") else []
    if content is None and calls:
        content = ""
    if not isinstance(content, str) or (not content.strip() and not calls):
        raise ValueError("teacher result has no answer or tool call")
    if finish == "tool_calls" and not calls:
        raise ValueError("teacher result has a tool call finish without calls")
    result = {"role": "assistant", "content": content}
    if calls:
        if len({call["id"] for call in calls}) != len(calls):
            raise ValueError("teacher result has repeated tool call IDs")
        result["tool_calls"] = calls
    if "reasoning_content" in value:
        if not isinstance(value["reasoning_content"], str):
            raise ValueError("invalid teacher reasoning_content")
        result["reasoning_content"] = value["reasoning_content"]
    return result


def validate_ids(ids, vocab):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < vocab for i in ids)
    ):
        raise ValueError("expected nonempty token IDs within the teacher vocabulary")


def read_candidates(args, config, profile, profile_digest):
    index, group_splits = {}, {}
    for split in SPLITS:
        for row in jsonl(args.stage / f"requests.{split}.jsonl"):
            request_digest = row.pop("request_sha256")
            if (
                row["id"] in index
                or row["split"] != split
                or group_splits.setdefault(row["group_id"], split) != split
                or digest(row) != request_digest
            ):
                raise ValueError(
                    "stage contains a repeated, modified, or misplaced request"
                )
            index[row["id"]] = {
                key: row[key]
                for key in (
                    "pool",
                    "primary_domain",
                    "group_id",
                    "split",
                    "domain_label",
                )
            } | {
                "request_sha256": request_digest,
                "tool_names": set(tools_by_name(row["tools"])),
                "missing_tools": bool(row["missing_tool_schemas"]),
            }
    processed, prefix_splits = set(), {}
    results, dropped, traces = {split: [] for split in SPLITS}, Counter(), Counter()
    with args.teacher_results.open(encoding="utf-8") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if key in processed or key not in index:
                raise ValueError(f"duplicate or unknown teacher result: {key}")
            processed.add(key)
            request = index[key]
            split = request["split"]
            if (
                row["profile_sha256"] != profile_digest
                or row["request_sha256"] != request["request_sha256"]
            ):
                raise ValueError(f"teacher result identity mismatch: {key}")
            finish = row.get("finish_reason")
            if finish in {"error", "length", "context_limit"}:
                dropped[f"{split}:{finish}"] += 1
                continue
            if finish not in {"stop", "tool_calls"}:
                raise ValueError(f"unsupported finish reason: {key}")
            if request["missing_tools"]:
                dropped[f"{split}:missing_tool_schemas"] += 1
                continue
            response = assistant_message(row["assistant"], finish)
            prefix, output = row["prefix_ids"], row["output_ids"]
            validate_ids(prefix, profile["vocab_size"])
            validate_ids(output, profile["vocab_size"])
            prefix_hash = digest(prefix)
            if prefix_splits.setdefault(prefix_hash, split) != split:
                raise ValueError(
                    "the target tokenizer produced the same prefix in two splits"
                )
            if (
                request["domain_label"] == "provisional"
                and not args.allow_provisional_labels
            ):
                dropped[f"{split}:provisional_domain"] += 1
                continue
            p, o = len(prefix), len(output)
            bucket = next(
                (
                    name
                    for name, cap in config["length_buckets"].items()
                    if p + o <= cap
                ),
                None,
            )
            if not bucket:
                dropped[f"{split}:over_recipe_context"] += 1
                continue
            tool_names = {
                call["function"]["name"] for call in response.get("tool_calls", [])
            }
            if tool_names - request["tool_names"]:
                traces[f"{split}:unknown_target_tool_name"] += 1
            results[split].append(
                {
                    "id": key,
                    "group_id": request["group_id"],
                    "pool": request["pool"],
                    "primary_domain": request["primary_domain"],
                    "length_bucket": bucket,
                    "prefix_tokens": p,
                    "output_tokens": o,
                    "total_tokens": p + o,
                    "prefix_digest": prefix_hash,
                    "teacher_offset": offset,
                }
            )
    return results, {
        "teacher_results": len(processed),
        "requests": len(index),
        "missing_results": len(index) - len(processed),
        "excluded": dict(dropped),
        "teacher_diagnostics": dict(traces),
        "eligible_by_split": {split: len(events) for split, events in results.items()},
    }


def train_quotas(config, count):
    if count % 100:
        raise ValueError(
            "train event count must be a multiple of 100 for the recipe percentages"
        )
    unit = count // 100
    lengths = config["domain_length_percent"]
    domains = {domain: sum(pct) * unit for domain, pct in lengths.items()}
    pools = {
        (pool, domain): pct * unit
        for pool, spec in config["pools"].items()
        for domain, pct in spec["domain_percent"].items()
    }
    domain_lengths = {
        (domain, bucket): pct * unit
        for domain, values in lengths.items()
        for bucket, pct in zip(config["length_buckets"], values, strict=True)
    }
    long_prefix = config["long_prefix"]
    if long_prefix["min_prefix_tokens"] != 4096:
        raise ValueError("this quota solver requires min_prefix_tokens=4096")
    minimums = {
        domain: (
            sum(lengths[domain][2:])
            * unit
            * long_prefix["min_percent_of_events_over_4096"]
            + 99
        )
        // 100
        for domain in long_prefix["domains"]
    }
    return {
        "domain_counts": domains,
        "pool_domain_counts": pools,
        "domain_length_counts": domain_lengths,
        "min_long_prefix": minimums,
        "max_events_per_group": config["max_events_per_group"],
    }


def diagnostics(event, tags):
    p, o = event["prefix_tokens"], event["output_tokens"]
    tests = {
        "short": p <= 2048 and o <= 512,
        "long_input_short_output": p > 4096 and o <= 256,
        "short_input_long_output": p <= 2048 and o >= 1024,
        "long_input_long_output": p > 4096 and o >= 1024,
        "tool_multi_turn": "tool_calls" in tags and "multi_turn" in tags,
        "prefix_at_least_8192": p >= 8192,
    }
    return [tag for tag, applies in tests.items() if applies]


def export(args, selected):
    reports = {}
    for split, rows in selected.items():
        wanted = {row["id"]: row for row in rows}
        (
            domain,
            pool,
            bucket,
            diag,
            views,
            p_by_domain,
            o_by_domain,
            pool_domain,
            domain_length,
        ) = (Counter() for _ in range(9))
        group_ids = set()
        tokens, supervised = 0, 0
        with ExitStack() as stack:
            data = stack.enter_context(
                (args.output / f"{split}.jsonl").open("x", encoding="utf-8")
            )
            metadata = stack.enter_context(
                (args.output / f"{split}.events.jsonl").open("x", encoding="utf-8")
            )
            exact = stack.enter_context(
                (args.output / f"{split}.tokens.jsonl").open("x", encoding="utf-8")
            )
            prompts = None
            if split != "train":
                prompts = stack.enter_context(
                    (args.output / f"{split}.requests.jsonl").open(
                        "x", encoding="utf-8"
                    )
                )
            ledger = stack.enter_context(args.teacher_results.open(encoding="utf-8"))
            for request in jsonl(args.stage / f"requests.{split}.jsonl"):
                if request["id"] not in wanted:
                    continue
                event = wanted.pop(request["id"])
                ledger.seek(event.pop("teacher_offset"))
                response = json.loads(ledger.readline())
                answer = assistant_message(
                    response["assistant"], response["finish_reason"]
                )
                key = event["id"]
                put(
                    data,
                    {
                        "id": key,
                        "conversations": [*request["prefix"], answer],
                        "tools": request["tools"],
                    },
                )
                if prompts is not None:
                    put(
                        prompts,
                        {
                            "id": key,
                            "messages": request["prefix"],
                            "tools": request["tools"],
                        },
                    )
                prefix, output = response["prefix_ids"], response["output_ids"]
                put(
                    exact,
                    {
                        "id": key,
                        "input_ids": prefix + output,
                        "loss_mask": [0] * len(prefix) + [1] * len(output),
                    },
                )
                tags = diagnostics(event, request["tags"])
                if "repo_context" in request["tags"] and event["prefix_tokens"] >= 8192:
                    tags.append("repository_prefix_at_least_8192")
                primary_domain, length_bucket = (
                    event["primary_domain"],
                    event["length_bucket"],
                )
                p, o = event["prefix_tokens"], event["output_tokens"]
                output_band = (
                    "le_256"
                    if o <= 256
                    else (
                        "257_1024"
                        if o <= 1024
                        else "1025_4096" if o <= 4096 else "gt_4096"
                    )
                )
                p_by_domain[f"{primary_domain}:ge_4096"] += p >= 4096
                p_by_domain[f"{primary_domain}:ge_8192"] += p >= 8192
                o_by_domain[f"{primary_domain}:{output_band}"] += 1
                meta = (
                    event
                    | {
                        key: request[key]
                        for key in (
                            "source_row_id",
                            "source_locator",
                            "source_tag",
                            "domain_label",
                            "tags",
                            "request_sha256",
                        )
                    }
                    | {
                        "diagnostic_tags": tags,
                        "finish_reason": response["finish_reason"],
                    }
                )
                if split == "train":
                    meta["view"] = (
                        "train_core"
                        if event["total_tokens"] <= 4096
                        else (
                            "train_mid"
                            if event["total_tokens"] <= 8192
                            else "train_long"
                        )
                    )
                    views[meta["view"]] += 1
                put(metadata, meta)
                group_ids.add(event["group_id"])
                domain[primary_domain] += 1
                pool[event["pool"]] += 1
                bucket[length_bucket] += 1
                pool_domain[f"{event['pool']}:{primary_domain}"] += 1
                domain_length[f"{primary_domain}:{length_bucket}"] += 1
                diag.update(tags)
                tokens += event["total_tokens"]
                supervised += event["output_tokens"]
        if wanted:
            raise ValueError(f"stage changed during export: {split}")
        reports[split] = {
            "events": len(rows),
            "unique_groups": len(group_ids),
            "pooled": dict(pool),
            "domain": dict(domain),
            "length_bucket": dict(bucket),
            "pool_domain": dict(pool_domain),
            "domain_length": dict(domain_length),
            "diagnostics": dict(diag),
            "prefix_exposure": dict(p_by_domain),
            "output_by_domain": dict(o_by_domain),
            "views": dict(views),
            "tokens": tokens,
            "supervised_tokens": supervised,
        }
    return reports


def select_events(args):
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    verify_stage(args.stage)
    config = read_recipe(args.stage / "recipe.yaml")
    profile_digest = sha(args.teacher_profile)
    profile = read_profile(args.teacher_profile, max(config["length_buckets"].values()))
    teacher_digest = sha(args.teacher_results)
    candidates, audit = read_candidates(args, config, profile, profile_digest)
    train_n = args.train_events or config["train_events"][args.size]
    plan = {"train": train_quotas(config, train_n)}
    for split in SPLITS[1:]:
        count = (
            getattr(args, f"{split}_per_domain")
            or config["evaluation_per_domain"][split]
        )
        plan[split] = {
            "domain_counts": dict.fromkeys(config["domain_length_percent"], count),
            "max_events_per_group": 1,
        }
    selected = {}
    for split in SPLITS:
        try:
            selected[split] = choose_events(
                candidates[split],
                **plan[split],
                seed=config["seed"],
                time_limit=args.solver_time_limit,
            )
        except QuotaError as error:
            error.report.update({"split": split, "teacher_audit": audit})
            raise
    args.output.mkdir(parents=True)
    counts = export(args, selected)
    if (
        sha(args.teacher_results) != teacher_digest
        or sha(args.teacher_profile) != profile_digest
    ):
        raise ValueError("teacher inputs changed during selection")
    verify_stage(args.stage)
    manifest = {
        "kind": "draft_dataset_v2_selection",
        "recipe_run": (
            "custom"
            if any(
                (args.train_events, args.validation_per_domain, args.test_per_domain)
            )
            else args.size
        ),
        "stage_sha256": sha(args.stage / "manifest.json"),
        "recipe_sha256": sha(args.stage / "recipe.yaml"),
        "teacher_results_sha256": teacher_digest,
        "teacher_profile_sha256": profile_digest,
        "teacher_profile": profile,
        "allow_provisional_labels": args.allow_provisional_labels,
        "teacher_audit": audit,
        "counts": counts,
        "sha256": {
            path.name: sha(path)
            for path in sorted(args.output.iterdir())
            if path.is_file()
        },
    }
    write_json(args.output / "manifest.json", manifest)
    return manifest
