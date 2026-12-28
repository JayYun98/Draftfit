import itertools
import random
import unittest

from pydantic import ValidationError

from draftfit.research.papers.caltree.method import CalTreeConfig


def replay(edges, budget, target=()):
    return CalTreeConfig(
        method="caltree",
        budget=budget,
        target_tokens=list(target),
        edges=[
            dict(parent=p, token=t, frequency=f, conditional=c) for p, t, f, c in edges
        ],
        output_dir="unused",
    ).execute()


class CalTreeTests(unittest.TestCase):
    def test_compare_on_both_branches(self):
        edges = [(0, 10, 0.6, 0.75), (0, 20, 0.4, 0.25), (1, 30, 0.5, 0.8)]
        result = replay(edges, 2, [10, 30])
        self.assertEqual(result["frequency"], dict(nodes=[1, 2], matched_prefix=1))
        self.assertEqual(result["conditional"], dict(nodes=[1, 3], matched_prefix=2))
        other = replay(edges, 2, [20, 30])
        self.assertEqual(other["frequency"]["matched_prefix"], 1)
        self.assertEqual(other["conditional"]["matched_prefix"], 0)
        self.assertEqual(replay(edges, 3, [20, 30])["frequency"]["matched_prefix"], 1)

    def test_exhaustive_ancestor_closed_subsets(self):
        rng = random.Random(31111)
        for _ in range(32):
            edges = [
                (rng.randrange(i), i, rng.randrange(5) / 4, rng.randrange(5) / 4)
                for i in range(1, 8)
            ]
            for budget in range(9):
                result = replay(edges, budget)
                for col, name in enumerate(("frequency", "conditional"), 2):
                    mass = [1]
                    for edge in edges:
                        mass.append(mass[edge[0]] * edge[col])
                    size = min(len(edges), budget)
                    best = max(
                        sum(mass[i] for i in subset)
                        for subset in itertools.combinations(range(1, 8), size)
                        if all(edges[i - 1][0] in (0, *subset) for i in subset)
                    )
                    nodes = result[name]["nodes"]
                    self.assertEqual(len(set(nodes)), size)
                    self.assertEqual(len(nodes), size)
                    for pos, i in enumerate(nodes):
                        self.assertIn(edges[i - 1][0], [0, *nodes[:pos]])
                    self.assertEqual(sum(mass[i] for i in nodes), best)

    def test_shallow_ties_and_tiny_products(self):
        tied = [(0, 1, 1, 0), (1, 1, 1, 1), (0, 2, 1, 0)]
        for result in replay(tied, 4).values():
            self.assertEqual(result["nodes"], [1, 3, 2])
        small = [(0, 1, 1e-200, 1), (1, 2, 1e-201, 1), (1, 3, 1e-200, 0)]
        self.assertEqual(replay(small, 2)["frequency"]["nodes"], [1, 3])
        self.assertEqual(replay([], 2)["conditional"]["nodes"], [])

    def test_bad_inputs(self):
        edge = (0, 1, 1, 1)
        for edges in [
            [edge, edge],
            [(1, 1, 1, 1)],
            [(-1, 2, 1, 1)],
            [(0, True, 1, 1)],
            [(0, 1, 1.1, 0)],
            [(0, 1, 0, float("nan"))],
        ]:
            with self.assertRaises(ValidationError):
                replay(edges, 1)
        with self.assertRaises(ValidationError):
            replay([edge], -1)
