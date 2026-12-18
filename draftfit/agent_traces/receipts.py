"""Resolve recorded training artifacts consistently for serving and comparison."""

from __future__ import annotations

import json
from pathlib import Path

from .recipes import REVISION, TARGET
from .storage import checkpoint_digest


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


def _training(receipt):
    training = receipt["training"]
    output = Path(receipt["output"]).resolve()
    if training.get("profile") == "tiny-cpu":
        if Path(training["target"]).resolve() != output / "target":
            raise ValueError("Invalid tiny target location.")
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


def serving_artifact(batch, arm):
    if batch is None:
        if arm != "target":
            raise ValueError("Choose a completed batch to use a draft.")
        return {"target": TARGET, "target_revision": REVISION}, None, None
    receipt = original(batch)
    training = _training(receipt)
    if arm == "target":
        return training, None, None
    name = {"adapted": "checkpoint", "baseline": "baseline"}[arm]
    return training, *_export(receipt, name)


def comparison(batch):
    """Allow older evaluation receipts while checking all available export digests."""
    receipt = original(batch)
    _training(receipt)
    for name in ("baseline", "checkpoint"):
        if name + "_sha256" in receipt:
            _export(receipt, name)
    return (Path(receipt["output"]).parent / "calls.jsonl").read_bytes(), receipt
