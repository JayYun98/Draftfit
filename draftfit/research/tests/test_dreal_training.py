"""A checkpoint must preserve the next proposal paths and AdamW update."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3ForCausalLM

from draftfit.research.config import load_recipe
from draftfit.research.papers.dreal.training import file_digest
from draftfit.research.runner import run
from draftfit.research.tests.test_latest_kv_tree import save_tokenizer
from draftfit.research.tests.test_research_methods import target_model


class DRealResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        target = target_model()
        draft = Qwen3ForCausalLM(target.config).eval()
        for name, model in (("draft", draft), ("target", target)):
            model.save_pretrained(self.root / name)
            save_tokenizer(self.root / name)
        self.recipe = self.root / "recipe.json"
        self.recipe.write_text(
            json.dumps(
                {
                    "method": "dreal_train",
                    "target_path": str(self.root / "target"),
                    "draft_path": str(self.root / "draft"),
                    "anchors": [[1, 3], [1, 7, 9]],
                    "steps": 2,
                    "output_dir": str(self.root / "first"),
                }
            )
        )

    def test_resumed_updates_and_pending_paths_match_uninterrupted(self):
        first = run(load_recipe(self.recipe))
        resumed = run(
            load_recipe(
                self.recipe,
                [
                    "steps=4",
                    f"resume_from={self.root}/first",
                    f"output_dir={self.root}/resumed",
                ],
            )
        )
        full = run(
            load_recipe(self.recipe, ["steps=4", f"output_dir={self.root}/full"])
        )
        self.assertEqual(first["updates"] + resumed["updates"], full["updates"])
        self.assertGreater(resumed["updates"][0]["gradient_norm"], 0)
        resumed_state, full_state = [
            torch.load(self.root / name / "training.pt", weights_only=True)
            for name in ("resumed", "full")
        ]
        for field in ("draft", "optimizer", "pending"):
            torch.testing.assert_close(
                resumed_state[field], full_state[field], rtol=0, atol=0
            )
        self.assertTrue(
            any(
                not torch.equal(p, full_state["draft"][k])
                for k, p in Qwen3ForCausalLM.from_pretrained(self.root / "draft")
                .state_dict()
                .items()
            )
        )

    def test_changed_context_or_stale_rollout_cannot_update(self):
        report = run(load_recipe(self.recipe))
        resume = [
            "steps=3",
            f"resume_from={self.root}/first",
            f"output_dir={self.root}/resumed",
        ]
        with self.assertRaisesRegex(ValueError, "schedule mismatch"):
            run(load_recipe(self.recipe, resume + ["anchors=[[1,3,1],[7,9]]"]))
        path = self.root / "first" / "training.pt"
        state = torch.load(path, weights_only=True)
        state["pending"][0]["proposal_log_probs"][0, 0] -= 1
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            run(load_recipe(self.recipe, resume))
        with path.open("rb") as stream:
            report["checkpoint_sha256"] = file_digest(stream)
        (path.parent / "result.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "pending proposals"):
            run(load_recipe(self.recipe, resume))
        self.assertFalse((self.root / "resumed").exists())
