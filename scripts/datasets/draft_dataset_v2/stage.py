"""Freeze raw task groups before emitting requests for the teacher."""

import hashlib
import json
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import yaml
from sources import (
    adapt,
    array,
    digest,
    doc_keys,
    document_prompt,
    json_text,
    read_source,
    source_group_key,
    tools_by_name,
)

HERE = Path(__file__).resolve().parent
RECIPE = HERE / "draft_dataset_v2.yaml"
SPLITS = ("train", "validation", "test")
GROUP_IDENTITY_VERSION = 4
PREFIX_FILE = "prefixes.jsonl"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def put(handle, row):
    handle.write(json_text(row) + "\n")


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            obj, handle, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        )
        handle.write("\n")


def read_recipe(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config["version"] != 2:
        raise ValueError("expected recipe version 2")
    buckets = dict(
        zip(("le_2k", "2k_4k", "4k_8k", "8k_12k"), (2048, 4096, 8192, 12288))
    )
    if config["length_buckets"] != buckets:
        raise ValueError("unsupported length buckets")
    config["length_buckets"] = buckets
    splits = config["group_split_percent"]
    if (
        set(splits) != set(SPLITS)
        or any(type(n) is not int or n <= 0 for n in splits.values())
        or sum(splits.values()) != 100
    ):
        raise ValueError("group split percentages must be positive and sum to 100")
    by_domain = Counter()
    for pool, source in config["pools"].items():
        if not re.fullmatch(r"[a-z0-9_]+", pool):
            raise ValueError("invalid pool name")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", source["repo"]):
            raise ValueError(f"{pool}: expected a Hub repository ID")
        if not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
            raise ValueError(f"{pool}: expected a pinned Hub revision")
        for domain, pct in source["domain_percent"].items():
            if type(pct) is not int or pct <= 0:
                raise ValueError(
                    f"{pool}: expected positive integer domain percentages"
                )
            by_domain[domain] += pct
    targets = config["domain_length_percent"]
    if set(targets) != set(by_domain) or sum(by_domain.values()) != 100:
        raise ValueError(
            "pool-domain percentages must cover the domain matrix and sum to 100"
        )
    for domain, percentages in targets.items():
        if (
            len(percentages) != len(buckets)
            or any(type(value) is not int or value < 0 for value in percentages)
            or sum(percentages) != by_domain[domain]
        ):
            raise ValueError(f"{domain}: pool-domain and domain-length quotas disagree")
    if set(config["long_prefix"]["domains"]) - set(targets):
        raise ValueError("unknown long-prefix domain")
    return config


class Groups:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        parent = self.parent.setdefault(key, key)
        while parent != key:
            self.parent[key] = self.parent[parent]
            key, parent = parent, self.parent[parent]
        return key

    def join(self, keys):
        roots = sorted({self.root(key) for key in keys})
        for root in roots[1:]:
            self.parent[root] = roots[0]


def freeze_groups(tasks, config, inherited, clusters, prior_documents):
    graph = Groups()
    for task in tasks:
        graph.join(task.aliases)
    for cluster in clusters:
        aliases = [source_group_key(row_id) for row_id in cluster]
        aliases.append("reviewed_cluster:" + digest(sorted(cluster)))
        graph.join(aliases)
    previous_by_group = {}
    for alias, (group, _) in inherited.items():
        if alias in graph.parent:
            previous_by_group.setdefault(group, []).append(alias)
    for aliases in previous_by_group.values():
        graph.join(aliases)
    anchors = {}
    for aliases in previous_by_group.values():
        for alias in aliases:
            root = graph.root(alias)
            frozen = inherited[alias]
            if anchors.setdefault(root, frozen) != frozen:
                raise ValueError(
                    "candidate aliases join two frozen groups; review the duplicate link first"
                )
    reserved_splits = {}
    for alias in graph.parent.keys() & prior_documents.keys():
        root, split = graph.root(alias), prior_documents[alias]
        if reserved_splits.setdefault(root, split) != split or (
            root in anchors and anchors[root][1] != split
        ):
            raise ValueError(
                "a task needs documents already assigned to different splits"
            )
    result = dict(inherited)
    for alias in graph.parent:
        root = graph.root(alias)
        if root in anchors:
            result[alias] = anchors[root]
            continue
        group = digest(["task_group", root])
        result[alias] = (group, reserved_splits.get(root) or split_for(group, config))
    return result


def split_for(key, config):
    roll = int(digest([config["seed"], key])[:16], 16) % 100
    for split in SPLITS:
        roll -= config["group_split_percent"][split]
        if roll < 0:
            return split
    raise ValueError("invalid split percentages")


def pick_positions(messages, capacity):
    options = [
        i for i, message in enumerate(messages) if message["role"] == "assistant"
    ]
    if len(options) <= capacity:
        return options
    ranked = [
        options[round(i * (len(options) - 1) / (capacity - 1))] for i in range(capacity)
    ]
    kinds = {bool(messages[i].get("tool_calls")) for i in ranked}
    if len(kinds) == 1:
        other = next(
            (i for i in options if bool(messages[i].get("tool_calls")) not in kinds),
            None,
        )
        if other is not None:
            ranked[len(ranked) // 2] = other
    return sorted(ranked)


def variants(task, split, assigned, config, document_splits):
    if not task.clue_docs:
        positions = (
            [len(task.messages)]
            if task.single_event
            else pick_positions(task.messages, 6)
        )
        for position in positions:
            yield str(position), task.messages[:position], []
        return
    docs = [content for _, content in task.clue_docs]
    question = task.messages[0]["content"]
    available = []
    for entry in task.extra_docs:
        keys = doc_keys(entry)
        owners = {assigned[key][1] for key in keys if key in assigned}
        owners.update(document_splits[key] for key in keys if key in document_splits)
        if not owners:
            owners.add(split_for(keys[1], config))
        if owners == {split}:
            available.append(entry)
    seen = set()
    for budget in config["longmit_extra_characters"]:
        total, chosen = 0, []
        for entry in available:
            width = len(entry[1])
            if entry[1] not in docs and total + width <= budget:
                chosen.append(entry)
                total += width
        key = tuple(entry[0] for entry in chosen)
        if key in seen:
            continue
        seen.add(key)
        content = document_prompt(question, docs + [content for _, content in chosen])
        docs_used = sorted(
            {key for entry in (*task.clue_docs, *chosen) for key in doc_keys(entry)}
        )
        yield f"docs-{budget}", [{"role": "user", "content": content}], docs_used


def requests(tasks, assigned, config, document_splits, prefix_splits):
    seen = set()
    for task in tasks:
        if task.domain not in config["pools"][task.pool]["domain_percent"]:
            continue
        group, split = assigned[task.aliases[0]]
        schema = tools_by_name(task.tools)
        for variant, messages, docs_used in variants(
            task, split, assigned, config, document_splits
        ):
            position = int(variant) if variant.isdecimal() else len(task.messages)
            expected = task.messages[position] if position < len(task.messages) else {}
            names = sorted(
                {
                    call["function"]["name"]
                    for message in [*messages, expected]
                    for call in message.get("tool_calls", [])
                }
            )
            key = digest([messages, task.tools])
            if prefix_splits.setdefault(key, split) != split:
                raise ValueError("an identical prefix crosses splits")
            namespace = (task.pool, key)
            if namespace in seen:
                continue
            seen.add(namespace)
            tags = []
            if names or task.tools:
                tags.append("tool_calls")
            if task.pool == "swe_smith":
                tags.append("repo_context")
            if sum(message["role"] == "user" for message in messages) > 1:
                tags.append("multi_turn")
            if task.pool == "longcite":
                docs_used = [
                    alias for alias in task.aliases if alias.startswith("document:")
                ]
            for identity in docs_used:
                if document_splits.setdefault(identity, split) != split:
                    raise ValueError(
                        f"an identical document crosses splits: {identity}"
                    )
            row = {
                "id": task.pool + ":" + key,
                "group_id": group,
                "split": split,
                "pool": task.pool,
                "primary_domain": task.domain,
                "domain_label": task.label,
                "source_row_id": task.row_id,
                "source_locator": task.locator,
                "source_tag": task.source_tag,
                "variant": variant,
                "tags": tags,
                "prefix": messages,
                "tools": task.tools,
                "observation_user_positions": [
                    i for i in task.observation_user_positions if i < len(messages)
                ],
                "document_keys": docs_used,
                "missing_tool_schemas": sorted(set(names) - set(schema)),
            }
            row["request_sha256"] = digest(row)
            yield row


def verify_stage(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "recipe.yaml",
        "groups.jsonl",
        "documents.jsonl",
        *(f"requests.{split}.jsonl" for split in SPLITS),
    }
    if PREFIX_FILE in manifest["sha256"]:
        expected.add(PREFIX_FILE)
    if (
        manifest["kind"] != "draft_dataset_v2_stage"
        or manifest.get("group_identity_version") != GROUP_IDENTITY_VERSION
        or not expected <= set(manifest["sha256"])
    ):
        raise ValueError("expected a complete v2 stage with the current grouping rules")
    for filename in expected:
        if sha(directory / filename) != manifest["sha256"][filename]:
            raise ValueError(f"stage digest mismatch: {filename}")
    return manifest


def read_prefix_splits(directory, manifest):
    if PREFIX_FILE in manifest["sha256"]:
        return {
            row["prefix_sha256"]: row["split"] for row in jsonl(directory / PREFIX_FILE)
        }
    # Older stages record only the prefixes they emitted themselves.
    return {
        digest([row["prefix"], row["tools"]]): split
        for split in SPLITS
        for row in jsonl(directory / f"requests.{split}.jsonl")
    }


def stage(args):
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    config = read_recipe(args.recipe)
    labels = (
        json.loads(args.domain_labels.read_text(encoding="utf-8"))
        if args.domain_labels
        else {}
    )
    if not isinstance(labels, dict) or any(
        domain not in config["domain_length_percent"] for domain in labels.values()
    ):
        raise ValueError("domain labels must map source row IDs to recipe domains")
    clusters = []
    if args.duplicate_clusters:
        clusters = json.loads(args.duplicate_clusters.read_text(encoding="utf-8"))
        if not isinstance(clusters, list) or any(
            not isinstance(group, list)
            or len(group) < 2
            or any(not isinstance(row, str) for row in group)
            for group in clusters
        ):
            raise ValueError(
                "duplicate clusters must be lists of at least two source row IDs"
            )
    swe_tools = (
        array(args.swe_tools.read_text(encoding="utf-8")) if args.swe_tools else []
    )
    tools_by_name(swe_tools)
    inherited, document_splits, prefix_splits = {}, {}, {}
    if args.inherit_splits:
        prior = verify_stage(args.inherit_splits)
        if config["seed"] != read_recipe(args.inherit_splits / "recipe.yaml")["seed"]:
            raise ValueError("an inherited split must use the original seed")
        inherited = {
            row["alias"]: (row["group_id"], row["split"])
            for row in jsonl(args.inherit_splits / "groups.jsonl")
        }
        document_splits = {
            row["document_key"]: row["split"]
            for row in jsonl(args.inherit_splits / "documents.jsonl")
        }
        prefix_splits = read_prefix_splits(args.inherit_splits, prior)
    scanned, excluded, label_queue = Counter(), Counter(), Counter()
    tasks, seen = [], set()
    for pool, spec in config["pools"].items():
        for locator, raw in read_source(
            pool,
            spec,
            raw_dir=args.raw_dir,
            limit=args.limit_per_pool,
            shards=args.shards_per_pool,
            seed=config["seed"],
        ):
            scanned[pool] += 1
            try:
                task = adapt(
                    pool,
                    locator,
                    raw,
                    labels,
                    swe_tools,
                    max(config["longmit_extra_characters"]),
                )
            except (KeyError, TypeError, AttributeError, StopIteration):
                excluded[f"{pool}:unsupported_source_shape"] += 1
                continue
            except ValueError as exc:
                reason = str(exc)
                reason = (
                    reason
                    if re.fullmatch(r"[a-z_]+", reason)
                    else "invalid_source_value"
                )
                excluded[f"{pool}:{reason}"] += 1
                continue
            if task.row_id in seen:
                excluded[f"{pool}:repeat_source_row"] += 1
                continue
            seen.add(task.row_id)
            if task.domain not in spec["domain_percent"] or task.label == "provisional":
                label_queue[pool] += 1
            tasks.append(task)
    if not tasks:
        raise ValueError("no source rows could be staged")
    assigned = freeze_groups(tasks, config, inherited, clusters, document_splits)
    args.output.mkdir(parents=True)
    (args.output / "recipe.yaml").write_bytes(args.recipe.read_bytes())
    with (args.output / "groups.jsonl").open("x", encoding="utf-8") as handle:
        for alias, (group, split) in sorted(assigned.items()):
            put(handle, {"alias": alias, "group_id": group, "split": split})
    with (args.output / "domain_review.jsonl").open("x", encoding="utf-8") as handle:
        for task in tasks:
            if (
                task.domain not in config["pools"][task.pool]["domain_percent"]
                or task.label == "provisional"
            ):
                put(
                    handle,
                    {
                        "source_row_id": task.row_id,
                        "pool": task.pool,
                        "source_tag": task.source_tag,
                        "proposed_domain": task.domain,
                        "request": next(
                            m["content"] for m in task.messages if m["role"] == "user"
                        ),
                    },
                )
    counts, unavailable, by_split, assignment_counts = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    grouped = {assigned[task.aliases[0]] for task in tasks}
    assignment_counts.update(split for _, split in grouped)
    with ExitStack() as stack:
        files = {
            split: stack.enter_context(
                (args.output / f"requests.{split}.jsonl").open("x", encoding="utf-8")
            )
            for split in SPLITS
        }
        for row in requests(tasks, assigned, config, document_splits, prefix_splits):
            split, pool = row["split"], row["pool"]
            counts[f"{split}:{pool}:{row['primary_domain']}"] += 1
            by_split[split] += 1
            if row["missing_tool_schemas"]:
                unavailable[f"{split}:{pool}"] += 1
            put(files[split], row)
    with (args.output / "documents.jsonl").open("x", encoding="utf-8") as handle:
        for key, split in sorted(document_splits.items()):
            put(handle, {"document_key": key, "split": split})
    with (args.output / PREFIX_FILE).open("x", encoding="utf-8") as handle:
        for key, split in sorted(prefix_splits.items()):
            put(handle, {"prefix_sha256": key, "split": split})
    files = sorted(path for path in args.output.iterdir() if path.is_file())
    manifest = {
        "kind": "draft_dataset_v2_stage",
        "group_identity_version": GROUP_IDENTITY_VERSION,
        "source_mode": "local_input" if args.raw_dir is not None else "pinned_hub",
        "raw_input_sha256": (
            {pool: sha(args.raw_dir / f"{pool}.jsonl") for pool in config["pools"]}
            if args.raw_dir
            else {}
        ),
        "limit_per_pool": args.limit_per_pool,
        "shards_per_pool": args.shards_per_pool,
        "sources_scanned": dict(scanned),
        "source_exclusions": dict(excluded),
        "unique_source_tasks": len(tasks),
        "groups_by_split": dict(assignment_counts),
        "requests_by_split": dict(by_split),
        "requests_by_split_pool_domain": dict(counts),
        "requests_missing_tool_schema": dict(unavailable),
        "tasks_in_domain_review": dict(label_queue),
        "identity_files": {
            "domain_labels": sha(args.domain_labels) if args.domain_labels else None,
            "tool_schemas": sha(args.swe_tools) if args.swe_tools else None,
            "duplicate_clusters": (
                sha(args.duplicate_clusters) if args.duplicate_clusters else None
            ),
            "inherited_stage": (
                sha(args.inherit_splits / "manifest.json")
                if args.inherit_splits
                else None
            ),
        },
        "sha256": {path.name: sha(path) for path in files},
    }
    write_json(args.output / "manifest.json", manifest)
    return manifest
