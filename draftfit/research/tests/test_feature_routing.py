"""Routing controls on CPU; no external weights or dependency on author source."""

import unittest

import torch
from torch import nn

from draftfit.research.papers.dneo.method import attention_inputs, shared_context
from draftfit.research.papers.dynadflash.method import route


class RoutingTests(unittest.TestCase):
    def test_mofa_uses_normalized_inputs_and_excludes_masked_layers(self):
        layers = nn.ModuleList([nn.Module() for _ in range(3)])
        for layer in layers:
            layer.input_layernorm = nn.LayerNorm(4)
        x = torch.arange(24.0).view(2, 3, 4)
        hidden = (x, 2 * x, x.flip(-1), x + 50)
        bank = attention_inputs(layers, hidden)
        logits = torch.tensor([[[0.0, 1000.0, 1.0]]], requires_grad=True)
        allowed = torch.tensor([True, False, True])
        actual = shared_context(bank, logits, allowed, heads=2)
        p = torch.sigmoid(torch.tensor(1.0))
        expected = (1 - p) * layers[0].input_layernorm(x) + p * layers[
            2
        ].input_layernorm(x.flip(-1))
        torch.testing.assert_close(actual, expected[:, :, None].expand(-1, -1, 2, -1))
        actual.square().sum().backward()
        self.assertEqual(logits.grad[0, 0, 1].item(), 0.0)
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            shared_context(bank, logits, ~torch.ones_like(allowed), heads=2)

    def test_dynamic_query_is_only_the_final_tap(self):
        g = torch.Generator().manual_seed(19085)
        taps = torch.randn(2, 3, 5, 8, generator=g).bfloat16()
        gate = torch.randn(5, 8, generator=g, requires_grad=True)
        identity, _ = route(taps, torch.zeros_like(gate))
        self.assertTrue(torch.equal(identity, taps.flatten(-2)))
        scaled, gains = route(taps, gate)
        self.assertEqual(scaled.dtype, taps.dtype)
        torch.testing.assert_close(gains.sum(-1), torch.full((2, 3), 5.0))
        changed = taps.clone()
        changed[:, :, 0] += 1
        self.assertTrue(torch.equal(route(changed, gate)[1], gains))
        changed[:, :, -1] = 0
        self.assertTrue(torch.equal(route(changed, gate)[1], torch.ones_like(gains)))
        scaled.float().square().sum().backward()
        self.assertGreater(gate.grad.abs().sum().item(), 0.0)
