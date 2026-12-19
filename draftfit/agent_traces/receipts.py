"""Check trace lineage, recorded session membership and input snapshots."""

from __future__ import annotations

import json
from pathlib import Path

from draftfit.artifacts import file_digest


def original(batch):
    """Follow the single source of truth for reused outputs, including its split ledger."""
    batch = Path(batch).resolve()
    receipt = json.loads((batch / "result.json").read_text())
    output = Path(receipt["output"]).resolve()
    if not receipt.get("unchanged"):
        if output != batch / "training":
            raise ValueError("Unexpected training directory.")
        return receipt
    source = json.loads((output.parent / "result.json").read_text())
    if (
        source.get("unchanged")
        or source.get("snapshot_sha256") != receipt.get("snapshot_sha256")
        or source["fingerprint"] != receipt["fingerprint"]
        or source["checkpoint_sha256"] != receipt["checkpoint_sha256"]
        or output != Path(source["output"]).resolve()
        or output.name != "training"
    ):
        raise ValueError("Reused batch does not match its source.")
    return source


def _check_assignments(split):
    if not isinstance(split, dict) or set(split) not in (
        {"train", "eval"},
        {"train", "eval", "test"},
    ):
        raise ValueError("Invalid partitions")
    seen = set()
    for ids in split.values():
        if not isinstance(ids, list):
            raise ValueError("Invalid membership")
        for session in ids:
            if not isinstance(session, str) or not session or session in seen:
                raise ValueError("Invalid or duplicate session")
            seen.add(session)
    if not split["train"] or not split["eval"]:
        raise ValueError("Missing training or evaluation sessions")


def assignment_history(receipt):
    """Never replace a recorded ledger with only the currently active IDs."""
    training = receipt["training"]
    path = Path(receipt["output"]) / "session-split.json"
    try:
        active = training["split"]
        _check_assignments(active)
        if (
            "split_history" in training
            and Path(training["split_history"]).resolve() != path.resolve()
        ):
            raise ValueError("Unexpected ledger location")
        if "split_history_sha256" in receipt:
            if file_digest(path) != receipt["split_history_sha256"]:
                raise ValueError("Ledger digest mismatch")
        elif "split_history" not in training and not path.exists():
            return active  # Legacy batches recorded only the active split.
        history = json.loads(path.read_text())
        _check_assignments(history)
        if any(not set(ids).issubset(history[name]) for name, ids in active.items()):
            raise ValueError("Session membership changed")
        return history
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            "Restore the original session-split.json before reusing this batch."
        ) from exc


def legacy_selection(receipt):
    """Pre-ledger-digest selections recorded only a hash of the selected calls."""
    return (
        "selection" in receipt
        and "imported_sha256" not in receipt
        and "split_history_sha256" not in receipt
    )


def verify_snapshots(receipt, calls, lineage=None):
    """Verify the exact selected calls and pre-selection fork context for replay."""
    try:
        if file_digest(calls) != receipt["snapshot_sha256"]:
            raise ValueError("Selected calls snapshot mismatch.")
        if legacy_selection(receipt):
            raise ValueError(
                "This legacy selection lacks a lineage digest. Use --legacy-selection for a trusted export or train a new batch."
            )
        if "selection" in receipt:
            source = lineage or calls.with_name("all-calls.jsonl")
            if file_digest(source) != receipt["imported_sha256"]:
                raise ValueError("Lineage snapshot mismatch.")
        elif lineage is not None:
            raise ValueError("Unexpected lineage snapshot for this batch.")
    except (OSError, KeyError) as exc:
        raise ValueError(
            "Restore the original snapshot and its recorded digest."
        ) from exc
