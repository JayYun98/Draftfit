"""Width adapters around a native DFlash block."""

import unittest

import torch
from transformers import Qwen3Config

from draftfit.modeling.draft.dflash import DFlashDraftModel
from draftfit.research.papers.narrowspec.method import WidthDraft


def config(width):
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=width,
        intermediate_size=2 * width,
        num_hidden_layers=2,
        num_attention_heads=width // 8,
        num_key_value_heads=1,
        head_dim=8,
        num_target_layers=4,
        block_size=4,
        dflash_config={"target_layer_ids": [0, 3], "mask_token_id": 0},
    )
    cfg._attn_implementation = "sdpa"
    return cfg


class WidthTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(23835)
        self.inputs = (
            torch.randn(2, 4, 32, generator=rng),
            torch.randn(2, 7, 64, generator=rng),
            torch.arange(11)[None].expand(2, -1),
        )
        self.readout = torch.randn(64, 32, generator=rng)

    def test_equal_width_strict_native_parity(self):
        model = WidthDraft(config(32), target_width=32)
        native = DFlashDraftModel(config(32))
        native.load_state_dict(model.body.state_dict(), strict=True)
        x, context, positions = self.inputs
        expected = native(
            noise_embedding=x,
            target_hidden=context,
            position_ids=positions,
            is_causal=False,
        )
        torch.testing.assert_close(model(*self.inputs), expected, atol=0, rtol=0)
        self.assertIs(model.folded_weight(self.readout), self.readout)
        self.assertFalse(any("adapter" in k for k in model.state_dict()))

    def test_fold_reload_and_gradient_paths(self):
        for width in (16, 8):
            model = WidthDraft(config(width), target_width=32)
            restored = WidthDraft(config(width), target_width=32)
            restored.load_state_dict(model.state_dict(), strict=True)
            logits = model(*self.inputs) @ self.readout.T
            torch.testing.assert_close(
                restored(*self.inputs) @ self.readout.T, logits, atol=0, rtol=0
            )
            folded = (
                restored.block_states(*self.inputs)
                @ restored.folded_weight(self.readout).T
            )
            torch.testing.assert_close(folded, logits)
            logits.square().mean().backward()
            folded.square().mean().backward()
            for p, q in zip(model.parameters(), restored.parameters(), strict=True):
                self.assertIsNotNone(p.grad)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=1e-4)
            self.assertGreater(model.input_adapter.weight.grad.norm().item(), 0)
            self.assertGreater(model.output_adapter.weight.grad.norm().item(), 0)
            bad = model.state_dict()
            del bad["output_adapter.weight"]
            with self.assertRaisesRegex(RuntimeError, "output_adapter"):
                restored.load_state_dict(bad, strict=True)

    def test_reject_wider_or_wrong_backbone(self):
        with self.assertRaisesRegex(ValueError, "target_width"):
            WidthDraft(config(32), target_width=16)
        cfg = config(16)
        cfg.model_type = "qwen3_dflash2"
        with self.assertRaisesRegex(ValueError, "Qwen3 DFlash"):
            WidthDraft(cfg, target_width=32)
