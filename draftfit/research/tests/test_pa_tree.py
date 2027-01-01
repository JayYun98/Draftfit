import math
import unittest
from pathlib import Path

import torch
from pydantic import ValidationError

from draftfit.research.config import load_recipe
from draftfit.research.papers.pa_tree.method import (
    PATreeConfig,
    distill,
    edge_factors,
    sparse_labels,
)

RECIPE = Path(__file__).resolve().parents[3] / "examples/configs/research/pa-tree.yaml"


class SparseCDFTests(unittest.TestCase):
    def test_draw_moves_preference_at_equal_candidate_mass(self):
        left = load_recipe(str(RECIPE)).execute()
        right = load_recipe(str(RECIPE), ["draw=0.7"]).execute()
        self.assertEqual((left["best_candidate"], right["best_candidate"]), (1, 5))
        self.assertAlmostEqual(left["teacher_masses"][2], 3 / 7)
        self.assertAlmostEqual(left["loss"], math.log(5) + 3 * left["cdf_mse"])

    def test_grouping_matches_dense_sums_and_detaches_teacher(self):
        target = torch.arange(12, dtype=torch.double, requires_grad=True).view(2, 6)
        ids = torch.tensor([[0, 1, 5], [1, 3, 4]])
        labels, valid = sparse_labels(target, ids)
        self.assertFalse(labels.requires_grad)
        for i, row in enumerate(ids.tolist()):
            probs = target[i].softmax(0)
            cuts = [0, *(x for t in row for x in (t, t + 1)), len(probs)]
            bins = [probs[a:b] for a, b in zip(cuts, cuts[1:])]
            torch.testing.assert_close(labels[i], torch.stack([x.sum() for x in bins]))
            self.assertEqual(valid[i].tolist(), [bool(x.numel()) for x in bins])

    def test_gradient_and_empty_gaps(self):
        labels, valid = sparse_labels(
            torch.zeros(1, 4, dtype=torch.double), torch.tensor([[0, 3]])
        )
        x = torch.tensor(
            [[123.0, 1.0, 0.0, -2.0, 123.0]], dtype=torch.double, requires_grad=True
        )
        loss, masses, _ = distill(x, labels, valid)
        self.assertEqual(masses[~valid].tolist(), [0, 0])
        # Only bins 1, 2 and 3 exist. Include both outer CDF boundaries.
        a, b, c = x[0, 1:4].softmax(0)
        ref = (
            -(a.log() + 2 * b.log() + c.log()) / 4
            + 3 * ((a - 0.25) ** 2 + (a + b - 0.75) ** 2) / 5
        )
        torch.testing.assert_close(loss[0], ref)
        torch.testing.assert_close(
            torch.autograd.grad(loss.sum(), x)[0], torch.autograd.grad(ref, x)[0]
        )

    def test_depth_schedule(self):
        masses = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0], dtype=torch.double)
        for d, alpha in [(1, 0.85), (2, 0.65), (4, 0.65), (5, 0), (7, 0)]:
            smooth = 1 / (1 + math.exp(-0.1 / 0.08)) - 1 / (1 + math.exp(0.1 / 0.08))
            self.assertAlmostEqual(
                0.2 * edge_factors(masses, 0.2, d)[0].item(),
                (1 - alpha) * 0.2 + alpha * smooth,
            )

    def test_narrow_intervals_and_ranking(self):
        data = load_recipe(str(RECIPE)).model_dump()
        for overrides, winner in [
            (dict(bin_logits=[0, -40, 0, -39, 0], draw=1 / 3), 1),
            (dict(bin_logits=[0, -1000, 0, -900, 0], depth=5), 5),
            (dict(bin_logits=[0, -1000, 0, -999, 0], draw=1 / 3), 1),
            (dict(candidate_ids=[0, 6], draw=0.5), 0),
        ]:
            with self.subTest(overrides=overrides):
                result = PATreeConfig(**{**data, **overrides}).execute()
                self.assertEqual(result["best_candidate"], winner)

    def test_small_tail_after_dominant_token(self):
        target = torch.zeros(1, 151936, dtype=torch.double)
        target[0, 0] = 40
        labels, _ = sparse_labels(target, torch.tensor([[0]]))
        self.assertAlmostEqual(
            (labels[0, 2] / target.softmax(-1)[0, 1:].sum()).item(), 1, places=10
        )

    def test_bad_alignment(self):
        data = load_recipe(str(RECIPE)).model_dump()
        for key, val in [
            ("candidate_ids", [5, 1]),
            ("candidate_ids", [1, 1]),
            ("candidate_ids", [1, 7]),
            ("bin_logits", [0, 1]),
            ("draw", 1),
            ("depth", 0),
        ]:
            with self.subTest(key=key, val=val), self.assertRaises(ValidationError):
                PATreeConfig(**{**data, key: val})
