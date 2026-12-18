"""Resolve recorded training artifacts consistently for serving and comparison."""

from __future__ import annotations

import json
from pathlib import Path

from .recipes import REVISION, TARGET
from .storage import checkpoint_digest, file_digest, local_target_digest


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


def _training(receipt):
    training = receipt["training"]
    output = Path(receipt["output"]).resolve()
    if training.get("profile") == "tiny-cpu":
        if Path(training["target"]).resolve() != output / "target":
            raise ValueError("Invalid tiny target location.")
        if (
            "target_sha256" in receipt
            and local_target_digest(output / "target") != receipt["target_sha256"]
        ):
            raise ValueError("Missing or mismatched tiny target digest.")
    elif (training["target"], training["target_revision"]) != (TARGET, REVISION):
        raise ValueError("Unsupported trace target or revision.")
    return training


def _export(receipt, name):
    directory = Path(receipt["output"]).resolve() / name
    if Path(receipt["training"][name]).resolve() != directory:
        raise ValueError("Draft location differs from the training export.")
    expected = receipt.get(name + "_sha256")
    if not expected or checkpoint_digest(directory) != expected:
        raise ValueError(
            f"Missing or mismatched {name} digest. Check the batch or retrain."
        )
    training = receipt["training"]
    if (
        name == "checkpoint"
        and training.get("device") == "mps"
        and training.get("profile") != "tiny-cpu"
    ):
        from .head_updates import check_head_update

        check_head_update(directory.parent, training["metrics"]["optimizer_steps"])
    return directory, expected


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


def reusable(receipt):
    """A complete match must still be replayable, evaluable and deployable."""
    batch = Path(receipt["output"]).parent
    try:
        training = _training(receipt)
        if training.get("profile") == "tiny-cpu" and not receipt.get("target_sha256"):
            return False
        verify_snapshots(receipt, batch / "calls.jsonl")
        for name in ("baseline", "checkpoint"):
            _export(receipt, name)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def serving_artifact(batch, arm, *, bundle=None, expected=None):
    if expected is not None and arm != "adapted":
        raise ValueError("Expected an adapted draft.")
    if bundle is not None:
        from .bundle import read_bundle

        if arm != "adapted" or batch is not None:
            raise ValueError("A bundle serves only the adapted draft.")
        return read_bundle(bundle, expected)
    if batch is None:
        if arm != "target":
            raise ValueError("Choose a completed batch to use a draft.")
        return {"target": TARGET, "target_revision": REVISION}, None, None
    receipt = original(batch)
    training = _training(receipt)
    if arm == "target":
        return training, None, None
    name = {"adapted": "checkpoint", "baseline": "baseline"}[arm]
    directory, digest = _export(receipt, name)
    if expected is not None and digest != expected:
        raise ValueError("The batch no longer matches the installed draft.")
    return training, directory, digest


def comparison(batch, *, expected=None):
    """Allow older evaluation receipts while checking all available export digests."""
    receipt = original(batch)
    if expected is not None and (
        not expected or receipt.get("checkpoint_sha256") != expected
    ):
        raise ValueError("The batch no longer matches the selected draft.")
    _training(receipt)
    if "split_history_sha256" in receipt or "split_history" in receipt["training"]:
        assignment_history(receipt)
    for name in ("baseline", "checkpoint"):
        if name + "_sha256" in receipt:
            _export(receipt, name)
    return (Path(receipt["output"]).parent / "calls.jsonl").read_bytes(), receipt
