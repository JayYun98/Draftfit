"""Check the compact selector and the published table join."""

import unittest
from statistics import mean
from unittest.mock import patch

import torch

from draftfit.research.papers.specsearch import measurements, method


class SpecSearchTests(unittest.TestCase):
    def test_published_choices_and_join(self):
        rows = measurements.workloads()
        for attr, expected in (("idw", 99.48), ("jev", 97.52)):
            ratios = [row.rates[getattr(row, attr)] / max(row.rates) for row in rows]
            self.assertEqual(ratios.count(1), 8)
            self.assertAlmostEqual(100 * mean(ratios), expected, places=2)
        swapped = []
        for line in measurements._TABLE.strip().splitlines():
            fields = line.split()
            fields[4], fields[5] = fields[5], fields[4]
            swapped.append(" ".join(fields))
        with patch.object(measurements, "_TABLE", "\n".join(swapped)):
            with self.assertRaisesRegex(ValueError, "default SD"):
                measurements.workloads()

    def test_soft_rank_gradient_and_workload_offsets(self):
        rates = torch.tensor(
            [[1.0, 2.0, 3.0], [6.0, 5.0, 4.0]], dtype=torch.float64
        ).log()
        scores = torch.tensor(
            [[0.1, 0.2, -0.1], [0.3, -0.3, 0.4]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = method.objective(scores, rates)
        loss.backward()
        delta = scores.detach() - rates
        mse_grad = 2 * (delta - delta.mean(1, keepdim=True)) / scores.numel()
        rank_grad = ((10 * scores.detach()).softmax(1) - (10 * rates).softmax(1)) / 2
        torch.testing.assert_close(scores.grad, mse_grad + rank_grad)
        shifted = method.objective(scores + torch.tensor([[5.0], [-8.0]]), rates)
        torch.testing.assert_close(shifted, loss)

    def test_no_held_out_rate_leakage(self):
        rows = measurements.workloads()
        for axis in ("cap", "concurrency"):
            value = getattr(rows[0], axis)
            indices = [i for i, r in enumerate(rows) if getattr(r, axis) == value]
            changed = [
                r._replace(rates=(10000, 1, 1, 1, 1, 1, 1, 1)) if i in indices else r
                for i, r in enumerate(rows)
            ]
            before = torch.random.get_rng_state()
            original = method.evaluate(rows, by=axis, steps=3)
            poisoned = method.evaluate(changed, by=axis, steps=3)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            for a, b in zip(original, poisoned, strict=True):
                self.assertEqual([a[i] for i in indices], [b[i] for i in indices])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            method.predict(rows, [(256, 8)], steps=1)
