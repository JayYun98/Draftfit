"""Workspace trace recipes and the target used to select and replay their calls."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

TARGET = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
NATIVE_LIMIT = 4096


def target_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TARGET, revision=REVISION)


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
        }
        for name, recipe in _RECIPES.items()
    ]


@dataclass(frozen=True)
class ResolvedRecipe:
    training_settings: dict | None
    select_long_text: bool


def resolve_recipe(
    name: RecipeName | str, base_draft: str | Path | None
) -> ResolvedRecipe:
    recipe = _RECIPES[RecipeName(name)]
    if recipe.overrides is None:
        if base_draft is not None:
            raise ValueError("The CPU validation recipe initializes its own draft.")
        return ResolvedRecipe(None, recipe.select_long_text)
    if not base_draft:
        raise ValueError("Choose a local Qwen3-4B DSpark checkpoint directory.")
    return ResolvedRecipe(
        {
            "recipe": RecipeName.FULL.value,
            "base_draft": str(base_draft),
            **recipe.overrides,
        },
        recipe.select_long_text,
    )
