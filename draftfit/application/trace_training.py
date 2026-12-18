"""Compose a trace dataset and validated recipe with the shared local trainer."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from draftfit.agent_traces.replay_dataset import ReplayDataset
from draftfit.data.qwen3_4b import REVISION, TARGET


def train_batch(
    calls: list[dict],
    recipe: str,
    output: Path,
    *,
    previous_split=None,
    lineage_calls=None,
) -> dict:
    """Compatibility entry point for callers with selected trace calls."""
    return train_dataset(
        ReplayDataset(calls, previous_split, lineage_calls), recipe, output
    )


def _settings(recipe):
    base_draft = None
    profile = recipe
    settings = {}
    if recipe != "tiny-cpu":
        recipe_file = Path(recipe)
        if not recipe_file.is_file():
            raise ValueError("use tiny-cpu or a Qwen3-4B recipe JSON with base_draft")
        settings = json.loads(recipe_file.read_text())
        allowed = {
            "recipe",
            "base_draft",
            "device",
            "max_length",
            "max_steps",
            "max_eval_steps",
            "num_anchors",
            "trainable",
        }
        if not {"recipe", "base_draft"} <= set(settings) <= allowed or settings[
            "recipe"
        ] not in {
            "tiny-cpu",
            "qwen3-4b-dspark",
        }:
            raise ValueError("expected qwen3-4b-dspark recipe and a local base_draft")
        profile = settings["recipe"]
        base_draft = (recipe_file.parent / settings["base_draft"]).resolve(strict=True)
    for key in ("max_steps", "max_eval_steps", "max_length", "num_anchors"):
        if key in settings and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    trainable = settings.get("trainable", "all")
    if trainable not in {"all", "heads"}:
        raise ValueError("trainable must be all or heads")
    return profile, base_draft, settings, trainable


def train_dataset(dataset: ReplayDataset, recipe: str, output: Path) -> dict:
    """Return checkpoint path, metrics, replay fidelity counts and session split.

    tiny-cpu uses a seeded random teacher. qwen3-4b-dspark uses pinned Qwen3
    weights and one BF16 CUDA or MPS device. Both perform one pass over training calls.
    Losses are per-call means on the corresponding partition.
    """
    profile, base_draft, settings, trainable = _settings(recipe)
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("training output must be new or empty")
    from draftfit.training.dspark_replay import fit_windows

    diagnostics = []

    def groups(role, tokenizer, limit, cap):
        for diagnostic, windows in dataset.groups(role, tokenizer, limit, cap):
            yield windows
            diagnostics.append(diagnostic)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "training"
        result = fit_windows(
            groups,
            staged,
            profile=profile,
            base_draft=base_draft,
            settings=settings,
            trainable=trainable,
        )
        metrics = result["metrics"]
        for role in ("train", "eval"):
            metrics[role + "_calls"] = metrics.pop(role + "_samples")
        (staged / "session-split.json").write_text(json.dumps(dataset.history))
        staged.rename(output)
    return {
        "recipe": recipe,
        "profile": profile,
        "checkpoint": str(output / "checkpoint"),
        "baseline": str(output / "baseline"),
        "target": str(output / "target") if profile == "tiny-cpu" else TARGET,
        "target_revision": None if profile == "tiny-cpu" else REVISION,
        "base_draft": str(base_draft) if base_draft else None,
        **result,
        "split": dataset.split,
        "split_history": str(output / "session-split.json"),
        "replay_fidelity": _replay_fidelity(diagnostics),
        "replay": diagnostics,
        "source_fidelity": dataset.source_fidelity(),
    }


def _replay_fidelity(diagnostics):
    sources = {d["token_source"] for d in diagnostics}
    if sources == {"native"}:
        return "native"
    return "mixed" if "native" in sources else "template_reconstructed"
