"""Execute one workspace job against a private immutable dataset and resolved recipe."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from draftfit.agent_traces.collector import refresh_sources
from draftfit.agent_traces.dataset import prepare_snapshot
from draftfit.agent_traces.receipts import assignment_history, original
from draftfit.agent_traces.replay_dataset import ReplayDataset
from draftfit.agent_traces.tokenization import validate_snapshot
from draftfit.application.trace_artifacts import reusable
from draftfit.application.trace_recipes import NATIVE_BUDGETS, resolve_recipe
from draftfit.artifacts import (
    checkpoint_digest,
    encode,
    file_digest,
    local_target_digest,
    save,
)
from draftfit.data.qwen3_4b import target_tokenizer


def inspect_sources(sources, budget=None):
    """Report usable calls and optional token fidelity without writing a batch."""
    with TemporaryDirectory() as temp:
        data = prepare_snapshot(sources, Path(temp))
        clients = Counter()
        native = timed = 0
        for call in data.calls:
            info = call["provenance"]
            clients[info.get("client", call["source"])] += 1
            native += "native_completion" in call
            timed += "started_ns" in info or "event_ns" in info
        report = {
            **data.summary,
            "native_pairs": native,
            "calls_by_client_or_source": dict(clients),
            "timestamped_calls": timed,
        }
        if budget is not None:
            report["native_replay"] = validate_snapshot(
                data.calls, target_tokenizer(), budget
            )
            report["verified_pairs"] = report["call_count"]
        if report["session_count"] >= 2:
            split = ReplayDataset(data.calls).split
            report["sessions_per_split"] = {
                name: len(keys) for name, keys in split.items()
            }
        return report


def _fingerprint(folder, dataset, recipe, settings):
    summary = dataset.summary
    digest = hashlib.sha256()
    if dataset.lineage is not None:
        print("Trace selection: " + encode(summary["selection"]), flush=True)
        digest.update(dataset.imported_digest.encode())
    digest.update(encode(recipe).encode())
    if settings is not None:
        digest.update(encode(settings).encode())
        if "base_draft" in settings:
            base = Path(settings["base_draft"])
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
    root = Path(__file__).resolve().parents[1]
    # Follow the owners of replay, supervision, training and export, not CLI shims.
    for module in (
        "agent_traces/tokenization.py",
        "agent_traces/lineage.py",
        "agent_traces/replay_dataset.py",
        "agent_traces/native.py",
        "agent_traces/functions.py",
        "agent_traces/invocation.py",
        "application/trace_recipes.py",
        "application/trace_training.py",
        "data/qwen3_4b.py",
        "training/dspark_replay.py",
        "training/dspark_updates.py",
        "training/model_loading.py",
        "training/backend.py",
        "training/controller.py",
        "training/metrics.py",
        "training/strategies/base.py",
        "algorithms/dspark/providers.py",
        "algorithms/common/dflash_family_model.py",
        "modeling/draft/dspark.py",
        "modeling/draft/dflash.py",
        "offline_capture/transformers.py",
        "export/to_hf.py",
    ):
        digest.update(module.encode())
        digest.update(hashlib.sha256((root / module).read_bytes()).digest())
    return digest.hexdigest(), recipe


def _previous(previous):
    if not previous:
        return None, None
    receipt = original(Path(previous).parent)
    return receipt, assignment_history(receipt)


def _reuse(previous, summary):
    if not previous or previous["fingerprint"] != summary["fingerprint"]:
        return None
    if not reusable(previous):
        return None
    return {
        **summary,
        "unchanged": True,
        "output": previous["output"],
        "checkpoint_sha256": previous["checkpoint_sha256"],
        "baseline_sha256": previous["baseline_sha256"],
    }


def run(manifest):
    folder = manifest.parent
    config = json.loads(manifest.read_text())
    recipe = config["recipe"]
    resolved = resolve_recipe(recipe, config.get("base_draft"), config.get("options"))
    sources = config["sources"]
    refresh_sources(sources)
    dataset = prepare_snapshot(
        sources,
        folder,
        text_tokenizer=target_tokenizer() if resolved.select_long_text else None,
    )
    summary = dataset.summary.copy()
    if recipe in NATIVE_BUDGETS:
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
    from draftfit.application.trace_training import train_dataset

    output = folder / "training"
    result = train_dataset(replay, training_recipe, output)
    summary["split_history_sha256"] = file_digest(output / "session-split.json")
    if result["profile"] == "tiny-cpu":
        summary["target_sha256"] = local_target_digest(output / "target")
    for name in ("baseline", "checkpoint"):
        checksum = checkpoint_digest(output / name)
        if not checksum:
            raise ValueError(f"The trainer did not write a reloadable {name}.")
        summary[name + "_sha256"] = checksum
    save(folder / "result.json", {**summary, "output": str(output), "training": result})


def main():
    os.umask(0o077)
    run(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
