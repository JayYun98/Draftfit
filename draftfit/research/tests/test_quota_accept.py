import itertools
import math
import unittest
from pathlib import Path

from pydantic import ValidationError

from draftfit.research.config import load_recipe
from draftfit.research.papers.quota_accept.method import QuotaAcceptConfig

RECIPE = (
    Path(__file__).resolve().parents[3] / "examples/configs/research/quota-accept.yaml"
)


class QuotaTests(unittest.TestCase):
    def audit(self, target, draft, draws):
        result = QuotaAcceptConfig(
            method="quota_accept",
            output_dir="unused",
            target_counts=target,
            draft_counts=draft,
            draws=draws,
        ).execute()
        # Exhaust the ordered candidate tuples, including repeated tokens.
        tokens = range(len(target))
        output = [0.0] * len(target)
        fallback = 0.0
        rates = result["accept_given_token_by_draw"]
        self.assertEqual(len(rates), draws)
        for path in itertools.product(tokens, repeat=draws):
            weight = math.prod(draft[i] / sum(draft) for i in path)
            for row, token in zip(rates, path):
                self.assertTrue(0 <= row[token] <= 1)
                output[token] += weight * row[token]
                weight *= 1 - row[token]
            fallback += weight
        self.assertAlmostEqual(result["fallback_probability"], fallback, places=13)
        self.assertAlmostEqual(result["acceptance"], 1 - fallback, places=13)
        for i in tokens:
            output[i] += fallback * result["fallback_distribution"][i]
            self.assertAlmostEqual(output[i], target[i] / sum(target), places=13)
        return result

    def test_recipe_reserves_common_token_for_second_draw(self):
        result = load_recipe(str(RECIPE)).execute()
        self.assertEqual(result, self.audit([1, 1], [3, 1], 2))
        self.assertEqual(result["acceptance"], 15 / 16)
        self.assertEqual(result["single_draw_overlap"], 3 / 4)
        self.assertEqual(result["accept_given_token_by_draw"][0], [0, 1])
        self.assertEqual(result["fallback_distribution"], [0, 1])

    def test_non_dyadic_root(self):
        # Token 1 needs 60% mass but appears at most 36% of the time.
        result = self.audit([2, 3], [4, 1], 2)
        self.assertLessEqual(abs(result["acceptance"] - 0.76), 2**-40)
        self.assertGreater(result["fallback_distribution"][0], 0)

    def test_boundaries_and_tied_ratios(self):
        self.assertEqual(self.audit([1, 0], [0, 2], 3)["acceptance"], 0)
        self.assertEqual(self.audit([2, 1], [4, 2], 4)["acceptance"], 1)
        self.assertEqual(self.audit([2, 3], [4, 1], 1)["acceptance"], 0.6)
        self.audit([0, 1, 2, 3], [1, 1, 2, 0], 3)

    def test_invalid_inputs(self):
        data = load_recipe(str(RECIPE)).model_dump()
        for key, value in [
            ("target_counts", [0, 0]),
            ("draft_counts", [1]),
            ("draft_counts", [2, -1]),
            ("draft_counts", [True, 1]),
            ("draws", 0),
            ("draws", 9),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValidationError):
                QuotaAcceptConfig(**{**data, key: value})
