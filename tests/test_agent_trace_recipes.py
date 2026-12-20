import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from draftfit.application.trace_recipes import (
    RecipeName,
    recipe_catalog,
    resolve_recipe,
)
from draftfit.data.qwen3_4b import REVISION, TARGET, target_tokenizer


class RecipeTests(unittest.TestCase):
    def test_saved_names_resolve_to_the_previous_training_profiles(self):
        base = Path("checkpoints/base")
        full = {"recipe": "qwen3-4b-dspark", "base_draft": str(base)}
        modes = {
            "qwen3-4b-dspark-native": (
                False,
                dict(
                    full,
                    max_length=4096,
                    max_steps=16,
                    max_eval_steps=4,
                    num_anchors=16,
                    trainable="heads",
                ),
            ),
            "tiny-cpu": (False, None),
            "qwen3-4b-dspark-native-8k": (
                False,
                dict(
                    full,
                    max_length=8192,
                    max_steps=16,
                    max_eval_steps=4,
                    num_anchors=16,
                    trainable="heads",
                ),
            ),
            "qwen3-4b-dspark": (True, full),
            "qwen3-4b-dspark-heads": (
                True,
                dict(
                    full,
                    max_length=512,
                    max_steps=16,
                    max_eval_steps=4,
                    num_anchors=16,
                    trainable="heads",
                ),
            ),
            "qwen3-4b-dspark-smoke": (
                False,
                dict(
                    full,
                    max_length=128,
                    max_steps=1,
                    max_eval_steps=1,
                    num_anchors=2,
                    trainable="heads",
                ),
            ),
        }
        self.assertEqual(set(RecipeName), set(modes))
        catalog = {entry["name"]: entry for entry in recipe_catalog()}
        self.assertEqual(set(catalog), set(modes))
        for name, (select, settings) in modes.items():
            with self.subTest(name=name):
                resolved = resolve_recipe(name, base if settings else None)
                self.assertEqual(resolved.training_settings, settings)
                self.assertEqual(resolved.select_long_text, select)
                self.assertEqual(
                    catalog[name]["requires_base_draft"], settings is not None
                )
                self.assertTrue(catalog[name]["description"])

    def test_tokenizer_uses_the_pinned_teacher_revision(self):
        auto = Mock()
        with patch.dict(sys.modules, transformers=SimpleNamespace(AutoTokenizer=auto)):
            self.assertIs(target_tokenizer(), auto.from_pretrained.return_value)
        auto.from_pretrained.assert_called_once_with(TARGET, revision=REVISION)
