"""Execute one workspace job against a private immutable dataset and resolved recipe."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

from .collector import refresh_sources
from .dataset import prepare_snapshot
from .recipes import RecipeName, resolve_recipe, target_tokenizer
from .storage import encode, save


def checkpoint_digest(directory):
    directory = Path(directory)
    config = directory / "config.json"
    weights = sorted(directory.glob("*.safetensors"))
    if not config.is_file() or not weights:
        return None
    digest = hashlib.sha256()
    for item in [config, *weights, *sorted(directory.glob("*.safetensors.index.json"))]:
        digest.update(item.name.encode())
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def run(manifest):
    folder = manifest.parent
    config = json.loads(manifest.read_text())
    recipe = config["recipe"]
    resolved = resolve_recipe(recipe, config.get("base_draft"))
    sources = config["sources"]
    refresh_sources(sources)
    dataset = prepare_snapshot(
        sources,
        folder,
        text_tokenizer=target_tokenizer() if resolved.select_long_text else None,
    )
    summary = dataset.summary.copy()
    if recipe == RecipeName.NATIVE:
        from .tokenization import validate_snapshot

        validate_snapshot(dataset.calls, target_tokenizer())
    digest = hashlib.sha256()
    if dataset.lineage is not None:
        print("Trace selection: " + encode(summary["selection"]), flush=True)
        digest.update(dataset.imported_digest.encode())
    digest.update(encode(recipe).encode())
    settings = resolved.training_settings
    if settings is not None:
        base = Path(settings["base_draft"])
        digest.update(encode(settings).encode())
        base_digest = checkpoint_digest(base)
        if base_digest is None:
            raise ValueError(
                "The base draft no longer contains config.json and model weights."
            )
        digest.update(base_digest.encode())
        recipe_file = folder / "recipe.json"
        save(recipe_file, settings)
        recipe = str(recipe_file)
    digest.update(summary["snapshot_sha256"].encode())
    for package in ("torch", "transformers"):
        digest.update(version(package).encode())
    for module in (
        "trainer.py",
        "tokenization.py",
        "lineage.py",
        "replay_dataset.py",
        "recipes.py",
        "native.py",
        "invocation.py",
    ):
        digest.update(Path(__file__).with_name(module).read_bytes())
    fingerprint = digest.hexdigest()
    summary["fingerprint"] = fingerprint
    previous_split = None
    previous = config.get("previous")
    if previous:
        receipt = json.loads(Path(previous).read_text())
        split_file = Path(receipt["output"]) / "session-split.json"
        if split_file.is_file():
            previous_split = json.loads(split_file.read_text())
        else:
            original = (
                receipt
                if receipt.get("training")
                else json.loads(
                    (Path(receipt["output"]).parent / "result.json").read_text()
                )
            )
            previous_split = original["training"]["split"]
        if (
            receipt["fingerprint"] == fingerprint
            and receipt.get("checkpoint_sha256")
            and checkpoint_digest(Path(receipt["output"]) / "checkpoint")
            == receipt["checkpoint_sha256"]
        ):
            save(
                folder / "result.json",
                {
                    **summary,
                    "unchanged": True,
                    "output": receipt["output"],
                    "checkpoint_sha256": receipt["checkpoint_sha256"],
                },
            )
            dataset.discard_duplicate()
            return
    output = folder / "training"
    from .replay_dataset import ReplayDataset
    from .trainer import train_dataset

    replay = ReplayDataset(
        dataset.calls, previous_split=previous_split, lineage_calls=dataset.lineage
    )
    result = train_dataset(replay, recipe, output)
    summary["checkpoint_sha256"] = checkpoint_digest(output / "checkpoint")
    if not summary["checkpoint_sha256"]:
        raise ValueError("The trainer did not write a reloadable checkpoint.")
    save(folder / "result.json", {**summary, "output": str(output), "training": result})


if __name__ == "__main__":
    os.umask(0o077)
    run(Path(sys.argv[1]))
