"""Corrected-token, stop and gradient contracts of the SoloSpec CPU recipe."""

import math
import unittest

import torch
from torch import nn

from draftfit.research.papers.solospec.method import (
    Residual,
    drafting,
    objective,
    verify,
)


class SoloSpecTests(unittest.TestCase):
    def test_first_disagreement_commits_teacher_and_discards_suffix(self):
        self.assertEqual(verify([2, 3, 4], [2, 8, 7], {0}, 3), ([2, 8], False))
        self.assertEqual(verify([2, 3], [2, 0], {0}, 3), ([2], True))
        self.assertEqual(verify([2, 3], [2, 8], {0}, 1), ([2], True))
        self.assertEqual(verify([2], [2], {0}, 0), ([], True))

    def test_overlap_products_and_teacher_detach(self):
        q = torch.zeros(2, 2, requires_grad=True)
        p = torch.tensor([[0.8, 0.2], [0.1, 0.9]]).log().requires_grad_()
        loss = objective(q, p)
        expected = 2.7 * (1 - (0.7 + 0.7 * 0.6) / 2) + 0.3 * math.log(2)
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertIsNone(p.grad)
        self.assertGreater(q.grad.abs().sum().item(), 0)

    def test_target_ignores_trained_residual_after_failed_draft(self):
        m = Residual(nn.Linear(2, 2, bias=False), 1)
        with torch.no_grad():
            m.down.weight.fill_(1)
            m.up.weight.fill_(1)
        x = torch.ones(1, 2)
        baseline = m.base(x)
        with self.assertRaises(RuntimeError), drafting([m]):
            torch.testing.assert_close(m(x) - baseline, torch.full_like(x, 4))
            raise RuntimeError("draft interrupted")
        torch.testing.assert_close(m(x), baseline)

    def test_roundtrip_keeps_learned_adapter_and_verified_results(self):
        import tempfile
        from pathlib import Path

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        from draftfit.research.papers.solospec.config import SoloSpecConfig
        from draftfit.research.runner import run
        from draftfit.research.tests.test_research_methods import target_model

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base"
            target_model().save_pretrained(base)
            vocab = {"?": 0, "train": 1, "evaluation": 2, "<|fim_pad|>": 3}
            PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="?")),
                unk_token="?",
            ).save_pretrained(base)
            cfg = SoloSpecConfig(
                method="solospec_greedy",
                model_path=str(base),
                train_prompts=["train"],
                eval_prompts=["evaluation"],
                steps=2,
                last_layers=2,
                rank=2,
                output_dir=str(root / "trained"),
            )
            result = run(cfg)
            artifact = root / "trained/adapter.pt"
            weights = torch.load(artifact, weights_only=True)
            self.assertTrue(
                any(v.abs().max() > 0 for k, v in weights.items() if "up" in k)
            )
            replay = run(
                cfg.model_copy(
                    update={
                        "steps": 0,
                        "seed": 123,
                        "adapter_path": str(artifact),
                        "output_dir": str(root / "eval"),
                    }
                )
            )
            self.assertEqual(replay["before"], result["after"])
            for k, v in torch.load(root / "eval/adapter.pt", weights_only=True).items():
                torch.testing.assert_close(v, weights[k], atol=0, rtol=0)

            import json

            config_path = base / "config.json"
            data = json.loads(config_path.read_text())
            data.update(layer_types=["sliding_attention"] * 3, sliding_window=4)
            config_path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "requires full attention"):
                run(cfg.model_copy(update={"output_dir": str(root / "sliding")}))
