"""Resolve recorded training artifacts consistently for serving and comparison."""

from __future__ import annotations

from pathlib import Path

from draftfit.agent_traces.receipts import (
    assignment_history,
    original,
    verify_snapshots,
)
from draftfit.artifacts import checkpoint_digest, local_target_digest
from draftfit.data.qwen3_4b import REVISION, TARGET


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
        from draftfit.training.dspark_updates import HEAD_LR, check_head_update

        check_head_update(
            directory.parent,
            training["metrics"]["optimizer_steps"],
            training.get("learning_rate", HEAD_LR),
        )
    return directory, expected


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
        from draftfit.export.dspark_bundle import read_bundle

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


def publish_bundle(batch: Path, destination: Path, expected=None):
    """Keep the portable artifact out of the batch and its reuse source."""
    from draftfit.export.dspark_bundle import publish

    batch = batch.expanduser().resolve(strict=True)
    training, source, digest = serving_artifact(batch, "adapted", expected=expected)
    if training.get("profile") != "qwen3-4b-dspark":
        raise ValueError("Only pinned Qwen3-4B DSpark batches are portable.")
    destination = destination.expanduser().resolve()
    if any(destination.is_relative_to(root) for root in (batch, source.parent.parent)):
        raise ValueError("Choose a bundle location outside the training batch.")
    return publish(source, destination, digest)
