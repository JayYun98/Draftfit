import unittest

import numpy as np
from pydantic import ValidationError

from draftfit.research.papers.acceptance_features.method import AcceptanceFeaturesConfig


def features(*rows):
    return AcceptanceFeaturesConfig(
        method="acceptance_features", tokens=list(rows), output_dir="unused"
    ).execute()


class AnswerFeatureTests(unittest.TestCase):
    def test_numerical_reference(self):
        rng = np.random.default_rng(35041)
        for count in (1, 2, 11, 37):
            p, q = rng.dirichlet(np.ones(5), size=(2, count))
            y = rng.integers(5, size=count)
            rows = [
                dict(emitted=int(i), target=a.tolist(), draft=b.tolist())
                for a, b, i in zip(p, q, y)
            ]
            result = features(*rows)
            indices = np.arange(count), y
            for key, values in {
                "expected_acceptance": 1 - np.abs(p - q).sum(axis=1) / 2,
                "realized_ratio": np.minimum(1, p[indices] / q[indices]),
                "greedy_agreement": (q.argmax(axis=1) == y).astype(float),
            }.items():
                for name, expected in {
                    "mean": values.mean(),
                    "minimum": values.min(),
                    "p10": np.percentile(values, 10),
                    "below_half": (values < 0.5).mean(),
                }.items():
                    self.assertAlmostEqual(result[key][name], expected, places=12)

    def test_emitted_token_not_target_mode(self):
        row = dict(emitted=1, target=[0.75, 0.25], draft=[0.25, 0.75])
        result = features(row, dict(row, special=True, emitted=0))
        self.assertEqual(result["scored_tokens"], 1)
        self.assertEqual(result["greedy_agreement"]["mean"], 1)
        self.assertEqual(result["expected_acceptance"]["below_half"], 0)
        self.assertAlmostEqual(result["realized_ratio"]["minimum"], 1 / 3)

    def test_zero_support_ties_and_roundoff(self):
        row = dict(emitted=0, target=[1, 0], draft=[0, 1])
        result = features(row, dict(row, draft=[0.5, 0.5]))
        self.assertEqual(result["realized_ratio"]["mean"], 1)
        self.assertEqual(result["greedy_agreement"]["p10"], 0.1)
        self.assertEqual(result["expected_acceptance"]["below_half"], 0.5)
        tiny = features(dict(row, draft=[1e-200, 1]))
        self.assertEqual(tiny["expected_acceptance"]["minimum"], 1e-200)
        almost = [0.5, 0.500000001]
        self.assertEqual(
            features(dict(row, target=almost, draft=almost))["expected_acceptance"][
                "mean"
            ],
            1,
        )

    def test_reject_invalid_rows(self):
        row = dict(emitted=0, target=[1, 0], draft=[0, 1])
        for rows in [
            [],
            [dict(row, special=True)],
            [dict(row, emitted=1)],
            [dict(row, emitted=-1)],
            [dict(row, emitted=2)],
            [dict(row, draft=[1])],
            [dict(row, draft=[0.1, 0.2])],
            [dict(row, target=[float("nan"), 0])],
            [dict(row, draft=[True, 0])],
            [row, dict(row, target=[1], draft=[1])],
        ]:
            with self.assertRaises(ValidationError):
                features(*rows)
