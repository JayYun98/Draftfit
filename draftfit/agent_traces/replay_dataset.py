"""Partition selected trace calls and replay bounded windows in snapshot order."""

import argparse
import hashlib
import heapq
import json
import os
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from draftfit.artifacts import encode, file_digest

from .lineage import split_call_sessions
from .receipts import assignment_history, legacy_selection, original, verify_snapshots
from .storage import CallSnapshot
from .tokenization import prompt_agreement, tokenize_call


def session_split(sessions, previous=None):
    """Seed missing partitions once; only unseen sessions may receive a new role."""
    active = set(sessions)
    if len(active) < 2:
        raise ValueError("at least two independent sessions are required")
    history = {name: set(ids) for name, ids in (previous or {}).items()}
    names = ("train", "eval", "test")
    if set(history) - set(names):
        raise ValueError("unknown session partition")
    for name in names:
        history.setdefault(name, set())
    known = set.union(*history.values())
    if len(known) != sum(map(len, history.values())):
        raise ValueError("overlapping previous session partitions")
    unseen = sorted(active - known, key=lambda s: hashlib.sha256(s.encode()).digest())
    for name in names[: 3 if len(active) >= 3 else 2]:
        if not active & history[name] and unseen:
            history[name].add(unseen.pop())
    quota = max(1, len(active) // 10)
    for name in ("eval", "test") if len(active) >= 3 else ("eval",):
        need = quota - len(active & history[name])
        for _ in range(min(need, len(unseen))):
            history[name].add(unseen.pop())
    history["train"].update(unseen)
    split = {name: sorted(ids & active) for name, ids in history.items()}
    if not split["train"] or not split["eval"]:
        raise ValueError(
            "need new independent sessions to restore a missing train/eval partition"
        )
    return split, {name: sorted(ids) for name, ids in history.items()}


def _diagnostics(call, tokenizer, replay):
    original = call.get("original_input_ids", call.get("input_ids"))
    diag = {k: call[k] for k in ("session_id", "trace_id", "call_id", "fidelity")}
    diag.update(
        token_source="native" if "native_completion" in call else "rendered",
        prompt_tokens=replay.prompt_length,
        response_tokens=len(replay.ids) - replay.prompt_length,
        original_input_diff=prompt_agreement(
            replay.ids[: replay.prompt_length], original
        ),
        source_template_matches=(
            call.get("chat_template", call.get("template")) == tokenizer.chat_template
            if "chat_template" in call or "template" in call
            else None
        ),
    )
    diag.update(windows=0, processed_response_tokens=0)
    return diag


def _windows(replay, limit, remaining, diag):
    for window in islice(replay.windows(limit), remaining):
        if not diag["windows"]:
            diag["dropped_prompt_tokens"] = replay.prompt_length - window.prompt_length
        diag["processed_response_tokens"] += (
            len(window.ids) - window.prompt_length - bool(diag["windows"])
        )
        diag["windows"] += 1
        yield window


def _budgeted_calls(selected, limit):
    """Round-robin calls within a role, keeping at most one budget in memory."""
    seen = Counter()

    def rank(call):
        owner = call.get("provenance", {}).get("contributor", "")
        seen[owner] += 1
        return seen[owner], owner

    # Every eligible call costs at least one window. Stable ties keep each
    # contributor's snapshot order; never buffer all the private call bodies.
    return heapq.nsmallest(limit, selected, key=rank)


class ReplayDataset:
    """Partition by fork family before assigning a capped budget to contributors."""

    def __init__(self, calls, previous_split=None, lineage_calls=None):
        self.calls = calls
        eligible = (
            {c["session_id"] for c in calls} if lineage_calls is not None else None
        )
        self.split, self.history = split_call_sessions(
            calls if lineage_calls is None else lineage_calls,
            previous_split,
            session_split,
            eligible_sessions=eligible,
        )
        if eligible is not None and eligible != set().union(*self.split.values()):
            raise ValueError("lineage snapshot does not cover all selected sessions")

    def source_fidelity(self):
        return dict(Counter(c["fidelity"] for c in self.calls))

    def groups(self, role, tokenizer, limit, max_windows=None):
        """Consume each call's iterator before advancing; its diagnostics count emitted windows."""
        if limit < 4:
            raise ValueError("max_length must allow at least four tokens")
        if max_windows is not None and max_windows < 1:
            raise ValueError("window budget must be positive")
        sessions = set(self.split[role])
        remaining = max_windows
        selected = (c for c in self.calls if c["session_id"] in sessions)
        if remaining is not None:
            selected = _budgeted_calls(selected, remaining)
        for call in selected:
            replay = tokenize_call(call, tokenizer, limit)
            diag = _diagnostics(call, tokenizer, replay)
            yield diag, _windows(replay, limit, remaining, diag)
            if remaining is not None:
                remaining -= diag["windows"]
                if remaining == 0:
                    break


def export_partitions(
    dataset,
    tokenizer,
    output,
    limit,
    train_budget=None,
    eval_budget=None,
    *,
    assignment_source=None,
):
    """Publish a new directory only after all partitions have replayed successfully."""
    if output.exists():
        raise FileExistsError(f"export directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    budgets = {"train": train_budget, "eval": eval_budget, "test": None}
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir(mode=0o700)
        for role, budget in budgets.items():
            counts[role] = 0
            with (staged / f"{role}.jsonl").open("x", encoding="utf8") as stream:
                for _, windows in dataset.groups(role, tokenizer, limit, budget):
                    for window in windows:
                        stream.write(
                            encode(
                                {"input_ids": window.ids, "loss_mask": window.loss_mask}
                            )
                            + "\n"
                        )
                        counts[role] += 1
        report = dict(
            split=dataset.split,
            split_history=dataset.history,
            windows=counts,
            max_length=limit,
            window_budgets=budgets,
        )
        if assignment_source:
            report["assignment_source"] = assignment_source
        (staged / "manifest.json").write_text(encode(report) + "\n", encoding="utf8")
        staged.rename(output)
    return report


def _ledger(calls, explicit, lineage=None):
    if calls.name == "calls.jsonl":
        if (calls.parent / "result.json").is_file():
            receipt = original(calls.parent)
            recorded = assignment_history(receipt)
            verify_snapshots(receipt, calls, lineage)
            if explicit and json.loads(explicit.read_text()) != recorded:
                raise ValueError(
                    "The supplied ledger conflicts with this batch's session-split.json."
                )
            return recorded
        if explicit is None:
            ledger = calls.parent / "training" / "session-split.json"
            if ledger.is_file():
                explicit = ledger
    return json.loads(explicit.read_text()) if explicit else None


def _legacy_dataset(calls):
    """Replay only selected bytes and existing roles. Never trust unhashed ancestors."""
    if calls.name != "calls.jsonl":
        raise ValueError("Expected calls.jsonl from a legacy selection.")
    receipt = original(calls.parent)
    if not legacy_selection(receipt):
        raise ValueError("Only legacy selections can use this recovery mode.")
    if receipt.get("snapshot_sha256") != file_digest(calls):
        raise ValueError("Selected calls snapshot mismatch.")
    if not (Path(receipt["output"]) / "session-split.json").is_file():
        raise ValueError("Restore the original legacy session-split.json.")
    history = assignment_history(receipt)
    dataset = ReplayDataset(CallSnapshot(calls), history)
    if dataset.split != receipt["training"]["split"] or dataset.history != history:
        raise ValueError("Cannot reproduce the recorded legacy assignments.")
    return dataset


def _dataset(args):
    if args.legacy_selection:
        if args.previous_split or args.lineage_calls:
            raise ValueError(
                "Legacy recovery uses the original ledger and selected calls only."
            )
        return _legacy_dataset(args.calls)
    lineage = args.lineage_calls
    if lineage is None and args.calls.name == "calls.jsonl":
        sibling = args.calls.with_name("all-calls.jsonl")
        if sibling.is_file():
            lineage = sibling
    previous = _ledger(args.calls, args.previous_split, lineage)
    return ReplayDataset(
        CallSnapshot(args.calls),
        previous,
        CallSnapshot(lineage) if lineage else None,
    )


def main(argv=None):
    from transformers import AutoTokenizer

    from draftfit.data.qwen3_4b import REVISION, TARGET

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calls", type=Path, help="Selected canonical calls JSONL")
    parser.add_argument("output", type=Path, help="New private export directory")
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        help="Local target tokenizer; defaults to the pinned Qwen3 tokenizer",
    )
    parser.add_argument(
        "--lineage-calls",
        type=Path,
        help="Complete snapshot before selection; defaults to sibling all-calls.jsonl",
    )
    parser.add_argument(
        "--previous-split",
        type=Path,
        help="Assignment ledger; defaults to training/session-split.json in a batch",
    )
    parser.add_argument(
        "--max-length", required=True, type=int, help="Maximum tokens per window"
    )
    parser.add_argument(
        "--legacy-selection",
        action="store_true",
        help="Recover a trusted pre-digest text batch using only its selected calls and saved session roles.",
    )
    parser.add_argument("--max-train-windows", type=int)
    parser.add_argument("--max-eval-windows", type=int)
    args = parser.parse_args(argv)
    if args.max_length < 4 or any(
        n is not None and n < 1 for n in (args.max_train_windows, args.max_eval_windows)
    ):
        parser.error("use max-length >= 4 and positive window budgets")
    dataset = _dataset(args)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_dir or TARGET,
        revision=None if args.tokenizer_dir else REVISION,
        local_files_only=True,
    )
    report = export_partitions(
        dataset,
        tokenizer,
        args.output,
        args.max_length,
        args.max_train_windows,
        args.max_eval_windows,
        assignment_source="legacy_recorded_split" if args.legacy_selection else None,
    )
    print(encode(report["windows"]))


if __name__ == "__main__":
    os.umask(0o077)
    main()
