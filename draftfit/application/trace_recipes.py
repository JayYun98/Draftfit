"""Workspace trace recipes and the target used to select and replay their calls."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal, TypedDict

from draftfit.data.qwen3_4b import NATIVE_LIMIT


class BatchOptions(TypedDict, total=False):
    max_steps: int
    max_eval_steps: int
    max_length: int
    num_anchors: int
    accumulation_steps: int
    learning_rate: float
    device: Literal["cpu", "auto", "cuda", "mps"]
    trainable: Literal["heads", "all"]


def validate_options(options, *, tiny, native_limit=None):
    """Check external CLI, saved schedule, and recipe values before allocating models."""
    if (
        not isinstance(options, dict)
        or options.keys() - BatchOptions.__annotations__.keys()
    ):
        raise ValueError("Unknown batch recipe option.")
    for key in (
        "max_steps",
        "max_eval_steps",
        "max_length",
        "num_anchors",
        "accumulation_steps",
    ):
        value = options.get(key, 1)
        if type(value) is not int or not 1 <= value <= 2**31 - 1:
            raise ValueError(
                f"{key} must be a positive integer within the 32-bit range"
            )
    if options.get("accumulation_steps", 1) > 256:
        raise ValueError("accumulation_steps must be at most 256")
    if "max_length" in options:
        limit = native_limit or (2048 if tiny else 40960)
        if not 4 <= options["max_length"] <= limit:
            raise ValueError(f"max_length must be between 4 and {limit} tokens")
    rate = options.get("learning_rate", 1e-4)
    if type(rate) not in (int, float) or not 0 < rate <= 1e-3:
        raise ValueError("learning_rate must be finite and in (0, 0.001]")
    if options.get("trainable", "all") not in ("heads", "all"):
        raise ValueError("trainable must be all or heads")
    devices = ("auto", "mps", "cuda", "cpu") if tiny else ("auto", "mps", "cuda")
    if options.get("device", "auto") not in devices:
        raise ValueError("device must be one of: " + ", ".join(devices))


class RecipeName(str, Enum):
    NATIVE = "qwen3-4b-dspark-native"
    NATIVE_LONG = "qwen3-4b-dspark-native-8k"
    HEADS = "qwen3-4b-dspark-heads"
    SMOKE = "qwen3-4b-dspark-smoke"
    TINY = "tiny-cpu"
    FULL = "qwen3-4b-dspark"


@dataclass(frozen=True)
class _Recipe:
    description: str
    select_long_text: bool
    # None initializes a tiny CPU draft; an empty dict uses the full Qwen defaults.
    overrides: dict | None


NATIVE_BUDGETS = {RecipeName.NATIVE: NATIVE_LIMIT, RecipeName.NATIVE_LONG: 8192}


def _native(limit):
    return _Recipe(
        "Adapt heads on verified Qwen3-4B token pairs, including short turns. "
        "Up to {max_steps} updates and {max_eval_steps} validation windows at {max_length} tokens.",
        False,
        dict(
            max_length=limit,
            max_steps=16,
            max_eval_steps=4,
            num_anchors=16,
            trainable="heads",
        ),
    )


_RECIPES = {
    **{name: _native(limit) for name, limit in NATIVE_BUDGETS.items()},
    RecipeName.HEADS: _Recipe(
        "Adapt the Markov and confidence heads. Up to {max_steps} updates and "
        "{max_eval_steps} validation windows at {max_length} tokens.",
        True,
        dict(
            max_length=512,
            max_steps=16,
            max_eval_steps=4,
            num_anchors=16,
            trainable="heads",
        ),
    ),
    RecipeName.SMOKE: _Recipe(
        "Validate your existing Qwen3 4B draft with one head update and one validation window.",
        False,
        dict(
            max_length=128,
            max_steps=1,
            max_eval_steps=1,
            num_anchors=2,
            trainable="heads",
        ),
    ),
    RecipeName.TINY: _Recipe(
        "Seeded tiny DSpark model for local CPU validation.", False, None
    ),
    RecipeName.FULL: _Recipe(
        "Fine-tune a compatible Qwen3 4B DSpark draft on BF16 CUDA or Apple MPS.",
        True,
        {},
    ),
}


def recipe_catalog():
    return [
        {
            "name": name.value,
            "description": recipe.description.format(**(recipe.overrides or {})),
            "requires_base_draft": recipe.overrides is not None,
            "defaults": {
                "device": "cpu" if recipe.overrides is None else "auto",
                "learning_rate": 0.001 if recipe.overrides is None else 0.0001,
                "trainable": "all",
                "accumulation_steps": 1,
                "num_anchors": 8 if recipe.overrides is None else 64,
                "max_length": 2048 if recipe.overrides is None else 4096,
                **(recipe.overrides or {}),
            },
        }
        for name, recipe in _RECIPES.items()
    ]


@dataclass(frozen=True)
class ResolvedRecipe:
    training_settings: dict | None
    select_long_text: bool


def resolve_recipe(
    name: RecipeName | str,
    base_draft: str | Path | None,
    options: BatchOptions | None = None,
) -> ResolvedRecipe:
    recipe = _RECIPES[RecipeName(name)]
    options = {} if options is None else options
    validate_options(
        options, tiny=recipe.overrides is None, native_limit=NATIVE_BUDGETS.get(name)
    )
    if recipe.overrides is None:
        if base_draft is not None:
            raise ValueError("The CPU validation recipe initializes its own draft.")
        settings = {"recipe": RecipeName.TINY.value, **options} if options else None
        return ResolvedRecipe(settings, recipe.select_long_text)
    if not base_draft:
        raise ValueError("Choose a local Qwen3-4B DSpark checkpoint directory.")
    return ResolvedRecipe(
        {
            "recipe": RecipeName.FULL.value,
            "base_draft": str(base_draft),
            **recipe.overrides,
            **options,
        },
        recipe.select_long_text,
    )
