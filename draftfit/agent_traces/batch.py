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
from .receipts import original
from .recipes import NATIVE_BUDGETS, resolve_recipe, target_tokenizer
from .storage import checkpoint_digest, encode, save


def _fingerprint(folder, dataset, recipe, settings):
    summary = dataset.summary
    digest = hashlib.sha256()
    if dataset.lineage is not None:
        print("Trace selection: " + encode(summary["selection"]), flush=True)
        digest.update(dataset.imported_digest.encode())
    digest.update(encode(recipe).encode())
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
        "head_updates.py",
        "tokenization.py",
        "lineage.py",
        "replay_dataset.py",
        "recipes.py",
        "native.py",
        "functions.py",
        "invocation.py",
    ):
        digest.update(Path(__file__).with_name(module).read_bytes())
    return digest.hexdigest(), recipe


def _previous(previous):
    if not previous:
        return None, None
    receipt = original(Path(previous).parent)
    split_path = Path(receipt["output"]) / "session-split.json"
    if split_path.is_file():
        return receipt, json.loads(split_path.read_text())
    return receipt, receipt["training"]["split"]


def _reuse(previous, summary):
    if not previous or previous["fingerprint"] != summary["fingerprint"]:
        return None
    output = Path(previous["output"])
    expected = previous.get("checkpoint_sha256")
    if not expected or checkpoint_digest(output / "checkpoint") != expected:
        return None
    return {
        **summary,
        "unchanged": True,
        "output": str(output),
        "checkpoint_sha256": expected,
        "baseline_sha256": previous.get("baseline_sha256"),
    }


def run(manifest):
    from .replay_dataset import ReplayDataset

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
    if recipe in NATIVE_BUDGETS:
        from .tokenization import validate_snapshot

        summary["native_replay"] = validate_snapshot(
            dataset.calls, target_tokenizer(), resolved.training_settings["max_length"]
        )
    summary["fingerprint"], training_recipe = _fingerprint(
        folder, dataset, recipe, resolved.training_settings
    )
    previous, split = _previous(config.get("previous"))
    if reused := _reuse(previous, summary):
        save(folder / "result.json", reused)
        dataset.discard_duplicate()
        return

    replay = ReplayDataset(
        dataset.calls, previous_split=split, lineage_calls=dataset.lineage
    )
    from .trainer import train_dataset

    output = folder / "training"
    result = train_dataset(replay, training_recipe, output)
    for name in ("baseline", "checkpoint"):
        checksum = checkpoint_digest(output / name)
        if not checksum:
            raise ValueError(f"The trainer did not write a reloadable {name}.")
        summary[name + "_sha256"] = checksum
    save(folder / "result.json", {**summary, "output": str(output), "training": result})


if __name__ == "__main__":
    os.umask(0o077)
    run(Path(sys.argv[1]))
