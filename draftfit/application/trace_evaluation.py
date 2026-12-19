"""Verify greedy DSpark decoding on reconstructed, session-disjoint prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path

import torch
import transformers

from draftfit.agent_traces import tokenization
from draftfit.application.trace_artifacts import comparison
from draftfit.artifacts import encode
from draftfit.inference import dspark, speculative
from draftfit.inference.dspark import context_limit, load_arms, model_digest
from draftfit.inference.speculative import configure_reference, decode, verifier_mode
from draftfit.modeling.draft import dflash


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def held_out(snapshot, receipt):
    if "snapshot_sha256" in receipt:
        if hashlib.sha256(snapshot).hexdigest() != receipt["snapshot_sha256"]:
            raise ValueError("raw calls snapshot SHA256 mismatch")
    elif receipt["training"]["recipe"] != "tiny-cpu":
        raise ValueError("missing snapshot_sha256 for production receipt")
    calls = [json.loads(line) for line in snapshot.splitlines()]
    training = receipt["training"]
    split = training["split"]
    test = _selected_sessions(split, calls)
    if "snapshot_sha256" not in receipt:
        _verify_legacy(calls, receipt)
    seen = set()
    for call in calls:
        key = tuple(call[k] for k in ("session_id", "trace_id", "call_id"))
        if key in seen:
            raise ValueError("duplicate call")
        seen.add(key)
    return [c for c in calls if c["session_id"] in test]


def _selected_sessions(split, calls):
    partitions = [set(split.get(name, [])) for name in ("train", "eval", "test")]
    assigned = set.union(*partitions)
    if (
        set(split) - {"train", "eval", "test"}
        or not partitions[0]
        or not partitions[1]
        or len(assigned) != sum(map(len, partitions))
        or assigned != {c["session_id"] for c in calls}
    ):
        raise ValueError("invalid session partition")
    if "test" in split and not partitions[2]:
        raise ValueError("An independent test partition requires more sessions.")
    return partitions[2] if "test" in split else partitions[1]


def _verify_legacy(calls, receipt):
    fingerprint = hashlib.sha256(encode("tiny-cpu").encode())
    for call in calls:
        fingerprint.update(b"\n" + encode(call).encode())
    if fingerprint.hexdigest() != receipt["fingerprint"]:
        raise ValueError("calls disagree with the legacy tiny batch fingerprint")


def _measure(args, cases, target, models, emit):
    for model in models.values():
        decode(target, model, cases[0][1], args.tokens)
    expected = {}
    records = []
    for trial in range(args.trials):
        for index, (key, ids, full_length) in enumerate(cases):
            if trial == 0:
                expected[key] = decode(target, None, ids, args.tokens)[0]
            arms = list(models)
            offset = (trial + index) % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                tokens, rounds, seconds = decode(target, models[arm], ids, args.tokens)
                row = dict(
                    kind="measurement",
                    trial=trial,
                    case=key,
                    arm=arm,
                    full_prompt_tokens=full_length,
                    prompt_tokens=len(ids),
                    prompt_sha256=digest(ids),
                    output_sha256=digest(tokens),
                    parity=tokens == expected[key],
                    reference_sha256=digest(expected[key]),
                    first_mismatch_index=next(
                        (
                            i
                            for i, (a, b) in enumerate(
                                zip(tokens, expected[key], strict=True)
                            )
                            if a != b
                        ),
                        None,
                    ),
                    decode_tokens=len(tokens) - 1,
                    seconds=seconds,
                    accepted_prefixes=rounds if arm != "target_only" else None,
                )
                records.append(row)
                emit(row)
    return records


def _summarize(records, models, trials):
    summary = {}
    for arm in models:
        rows = [r for r in records if r["arm"] == arm]
        speeds = []
        for trial in range(trials):
            sample = [r for r in rows if r["trial"] == trial]
            speeds.append(
                sum(r["decode_tokens"] for r in sample)
                / sum(r["seconds"] for r in sample)
            )
        prefixes = [n for r in rows for n in r["accepted_prefixes"] or []]
        summary[arm] = dict(
            parity=sum(r["parity"] for r in rows),
            requests=len(rows),
            median_decode_tok_s=statistics.median(speeds),
            trial_decode_tok_s=speeds,
            mean_accepted_prefix=statistics.mean(prefixes) if prefixes else None,
        )
    return summary


def _cases(args, selected, target, tokenizer, models):
    baseline, adapted = models["baseline"], models["adapted"]
    cases = []
    for call in selected:
        ids = tokenization.prompt_ids(call, tokenizer)
        used = ids[-args.prompt_window :] if args.prompt_window else ids
        if not used or len(used) + args.tokens > context_limit(
            target, baseline, adapted
        ):
            raise ValueError(
                "prompt exceeds model context; choose an explicit --prompt-window"
            )
        key = digest([call[k] for k in ("session_id", "trace_id", "call_id")])
        cases.append((key, used, len(ids)))
    return cases


def _provenance(
    args,
    receipt,
    runtime,
    target,
    tokenizer,
    models,
    selected,
    cases,
    snapshot,
):
    training = receipt["training"]
    return dict(
        kind="provenance",
        mode="session_replay",
        **runtime,
        verifier_mode=verifier_mode(target.device),
        finite_weights_checked=True,
        agent_execution=False,
        recipe=training["recipe"],
        target_revision=training["target_revision"],
        batch=receipt["fingerprint"],
        snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
        snapshot_check=(
            "raw_sha256" if "snapshot_sha256" in receipt else "legacy_tiny_fingerprint"
        ),
        evaluator_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(speculative.__file__).read_bytes()
            + Path(dspark.__file__).read_bytes()
            + Path(dflash.__file__).read_bytes()
        ).hexdigest(),
        weights={
            k: model_digest(m if m is not None else target) for k, m in models.items()
        },
        tokenization_sha256=hashlib.sha256(
            Path(tokenization.__file__).read_bytes()
        ).hexdigest(),
        template_sha256=digest(tokenizer.chat_template),
        platform=platform.platform(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        device=str(target.device),
        threads=torch.get_num_threads(),
        trials=args.trials,
        tokens=args.tokens,
        prompt_window=args.prompt_window,
        partition="test" if training["split"].get("test") else "eval",
        sessions=len({c["session_id"] for c in selected}),
        calls=len(cases),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        required=True,
        type=Path,
        help="Directory with calls.jsonl and result.json",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--expect-draft", help="Compare only the selected draft digest")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--prompt-window",
        type=int,
        help="Explicitly keep only the last N prompt tokens",
    )
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args(argv)
    if (
        args.tokens < 2
        or args.trials < 1
        or (args.prompt_window is not None and args.prompt_window < 1)
    ):
        parser.error("need >=2 tokens, positive trial count and positive window")
    snapshot, receipt = comparison(args.batch, expected=args.expect_draft)
    selected = held_out(snapshot, receipt)
    training = receipt["training"]
    runtime = configure_reference(args.device)
    target, tokenizer, models = load_arms(training, args.device)
    cases = _cases(args, selected, target, tokenizer, models)
    os.umask(0o077)
    with args.output.open("x") as stream:

        def emit(row):
            stream.write(encode(row) + "\n")
            stream.flush()

        emit(
            _provenance(
                args,
                receipt,
                runtime,
                target,
                tokenizer,
                models,
                selected,
                cases,
                snapshot,
            )
        )
        records = _measure(args, cases, target, models, emit)
        summary = _summarize(records, models, args.trials)
        result = dict(
            kind="summary", verifier_mode=verifier_mode(target.device), arms=summary
        )
        emit(result)
        print(encode(result))
        if not all(r["parity"] for r in records):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
