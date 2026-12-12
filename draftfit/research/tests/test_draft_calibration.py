"""Exact three-token controls for the one-position replay."""

import unittest
from fractions import Fraction as F
from unittest.mock import patch

import numpy as np
import torch

from draftfit.research.papers.draft_calibration.method import (
    audit,
    draw,
    marginal,
    prefixes,
    select,
)


class DraftCalibrationTest(unittest.TestCase):
    def test_exact_transition_and_stale_receipt(self):
        # Under a uniform verifier with target (1,2,3)/6, token 0 is accepted
        # half the time. Every rejected 0 becomes 2; other tokens stay put.
        p, q, stale = (
            torch.tensor(v, dtype=torch.float64)
            for v in ([1 / 6, 2 / 6, 3 / 6], [0.6, 0.3, 0.1], [1 / 3] * 3)
        )
        expected = [F(3, 10), F(3, 10), F(2, 5)]
        np.testing.assert_allclose(
            marginal(p, q, stale), list(map(float, expected)), atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(marginal(p, q, q), p.numpy(), atol=1e-14, rtol=0)
        result = audit(p, (q.log() * 0.6), 0.6, 7)
        self.assertLess(result["sample_max_event_error"], 0.02)
        self.assertLess(
            abs(result["sampled_acceptance"] - result["expected_acceptance"]), 0.02
        )
        self.assertGreater(result["sampled_stale_q_event_excess"], 0.02)

    def test_all_accept_and_all_reject(self):
        law = torch.tensor([0.0, 1.0], dtype=torch.float64)
        proposed = torch.ones(40, dtype=torch.long)
        for p, expected, accepted in [(law, 1, True), (1 - law, 0, False)]:
            out, flags = draw(p, law, proposed, torch.Generator().manual_seed(3))
            self.assertTrue((out == expected).all())
            self.assertTrue((flags == accepted).all())

    def test_baseline_first_on_tie_and_nonidentity_optimum(self):
        z = torch.tensor([0.0, 1.0], dtype=torch.float64)
        t, _ = select([(torch.softmax(z, 0), torch.zeros_like(z))])
        self.assertEqual(t, 1.0)
        t, _ = select([(torch.softmax(z / 0.6, 0), z)])
        self.assertEqual(t, 0.6)

    def test_disjointness_uses_token_ids(self):
        with patch(
            "draftfit.research.papers.draft_calibration.method.AutoTokenizer.from_pretrained"
        ) as load:
            tok = load.return_value
            tok.get_vocab.return_value = {"x": 0}
            tok.return_value = {"input_ids": [[0], [0]]}
            with self.assertRaisesRegex(ValueError, "distinct tokenized"):
                prefixes(("draft", "target"), ["x", " x"])
