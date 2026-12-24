import itertools
import math
import random
import unittest

from pydantic import ValidationError

from draftfit.research.papers.padding_allocation.method import PaddingAllocationConfig


def allocate(rows, budget):
    return PaddingAllocationConfig(
        method="padding_allocation",
        conditional_acceptance=rows,
        target_rows=budget,
        output_dir="unused",
    ).execute()


class PaddingAllocationTests(unittest.TestCase):
    def test_matches_exhaustive_prefix_search(self):
        rng = random.Random(47)
        for _ in range(32):
            rows = [
                [rng.choice([0, 0.25, 0.5, 0.75, 1]) for _ in range(3)]
                for _ in range(3)
            ]
            for spare in range(11):
                best = max(
                    sum(
                        math.prod(row[:j])
                        for row, k in zip(rows, ks)
                        for j in range(1, k + 1)
                    )
                    for ks in itertools.product(range(4), repeat=3)
                    if sum(ks) <= spare
                )
                result = allocate(rows, 3 + spare)
                ks = result["verification_lengths"]
                self.assertTrue(all(0 <= k <= 3 for k in ks))
                self.assertEqual(spare - sum(ks), result["unused_rows"])
                self.assertGreaterEqual(result["unused_rows"], 0)
                self.assertEqual(
                    sum(
                        math.prod(row[:j])
                        for row, k in zip(rows, ks)
                        for j in range(1, k + 1)
                    ),
                    best,
                )
                self.assertEqual(result["expected_accepted"], best)

    def test_positive_prefixes_below_float_range(self):
        u = math.ulp(0.0)
        self.assertEqual(allocate([[u, 0.5, 1]], 4)["expected_accepted"], 2 * u)
        plan = allocate([[1e-200, 1e-201], [1e-200, 1e-200]], 5)
        self.assertEqual(plan["verification_lengths"], [1, 2])
        self.assertEqual(plan["unused_rows"], 0)

    def test_ties_zeros_and_invalid_shapes(self):
        self.assertEqual(allocate([[1, 1], [1, 1]], 4)["verification_lengths"], [2, 0])
        self.assertEqual(allocate([[0, 1]], 4)["unused_rows"], 3)
        for rows, budget in [
            ([[1], [1]], 1),
            ([[1], [1, 1]], 3),
            ([[1.01]], 2),
            ([[float("nan")]], 2),
        ]:
            with self.assertRaises(ValidationError):
                allocate(rows, budget)
