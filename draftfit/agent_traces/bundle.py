"""Portable, inference-only DSpark artifacts. No batch or client dependencies."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .recipes import REVISION, TARGET
from .storage import checkpoint_digest, save

_MODEL_FILES = ("config.json", "model.safetensors")
_DESCRIPTOR = "bundle.json"


def _manifest(digest):
    return {
        "format": "draftfit-dspark-v1",
        "target": TARGET,
        "target_revision": REVISION,
        "draft_sha256": digest,
    }


def _files(folder, names):
    for name in names:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular {name} in the draft bundle.")


def _check_config(folder):
    config = json.loads((folder / "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("architectures") != ["DSparkDraftModel"]
        or config.get("speculators_target_model_path") != TARGET
        or config.get("speculators_target_revision") != REVISION
    ):
        raise ValueError(
            "Expected a DSpark draft trained on the pinned Qwen3-4B target."
        )


def read_bundle(directory, expected):
    """Only an independently supplied digest authorizes the model bytes."""
    if not expected:
        raise ValueError("Use --expect-draft with the digest provided by the trainer.")
    directory = directory.expanduser().resolve(strict=True)
    allowed = {*_MODEL_FILES, _DESCRIPTOR}
    if {p.name for p in directory.iterdir()} != allowed:
        raise ValueError("The inference bundle is incomplete or contains extra files.")
    _files(directory, allowed)
    if json.loads((directory / _DESCRIPTOR).read_text()) != _manifest(expected):
        raise ValueError("Bundle metadata does not match the pinned target and draft.")
    if checkpoint_digest(directory) != expected:
        raise ValueError("Bundle digest mismatch. Restore the original bundle.")
    _check_config(directory)
    return {"target": TARGET, "target_revision": REVISION}, directory, expected


def publish(batch, destination, verified):
    """Offer only the production draft; never copy a batch tree or a target."""
    batch = batch.expanduser().resolve(strict=True)
    training, source, digest = verified
    if training.get("profile") != "qwen3-4b-dspark":
        raise ValueError("Only pinned Qwen3-4B DSpark batches are portable.")
    destination = destination.expanduser().resolve()
    if any(destination.is_relative_to(root) for root in (batch, source.parent.parent)):
        raise ValueError("Choose a bundle location outside the training batch.")
    if destination.exists():
        raise ValueError("Choose a new bundle folder.")
    _files(source, _MODEL_FILES)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir(mode=0o700)
        for name in _MODEL_FILES:
            shutil.copyfile(source / name, stage / name)
        save(stage / _DESCRIPTOR, _manifest(digest))
        read_bundle(stage, digest)
        stage.rename(destination)
    return _manifest(digest)
