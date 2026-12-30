import random
import unittest
from pathlib import Path

from pydantic import ValidationError

from draftfit.research.config import load_recipe
from draftfit.research.papers.expert_footprint.method import ExpertFootprintConfig

RECIPE = (
    Path(__file__).resolve().parents[3]
    / "examples/configs/research/expert-footprint.yaml"
)


class FootprintTests(unittest.TestCase):
    def setUp(self):
        self.data = load_recipe(str(RECIPE)).model_dump()

    def replay(self):
        return ExpertFootprintConfig(**self.data).execute()

    def test_only_routes_change(self):
        before = self.replay()
        wide = before["candidates"][1]
        self.assertEqual(wide["distinct_per_layer"], [6, 4])
        self.assertEqual(wide["mean_distinct"], 5)
        self.assertEqual(wide["modeled_ms"], 7.5)
        self.assertEqual(before["shape_only"]["width"], 2)
        self.assertEqual(before["with_footprint"]["width"], 1)
        self.data["candidates"][1]["layers"] = [[[0, 1]] * 3, [[2, 3]] * 3]
        after = self.replay()
        self.assertEqual(after["shape_only"], before["shape_only"])
        self.assertEqual(after["with_footprint"]["width"], 2)
        self.assertEqual(after["candidates"][1]["modeled_ms"], 4.5)

    def test_bitmap_reference(self):
        rng = random.Random(32635)
        for _ in range(32):
            expected = []
            for shape in self.data["candidates"]:
                masks = [0] * 3
                layers = []
                for i in range(3):
                    layer = [rng.sample(range(8), 2) for _ in range(shape["width"] + 1)]
                    for route in layer:
                        for expert in route:
                            masks[i] |= 1 << expert
                    layers.append(layer)
                shape["layers"] = layers
                expected.append([m.bit_count() for m in masks])
            result = self.replay()
            for row, counts in zip(result["candidates"], expected):
                self.assertEqual(row["distinct_per_layer"], counts)
                self.assertAlmostEqual(
                    row["modeled_ms"], 1.5 + row["width"] / 2 + sum(counts) / 3
                )
            # Compare accepted lengths 1 and 1.5 by cross multiplication.
            costs = [12 + 2 * sum(expected[0]), 15 + 2 * sum(expected[1])]
            wide = 3 * costs[0] > 2 * costs[1]
            self.assertEqual(result["with_footprint"]["width"], 2 if wide else 1)

    def test_zero_staging_and_decimal_tie(self):
        self.data.update(base_ms=0.1, depth_ms=0, width_ms=0.1, expert_ms=0)
        result = self.replay()
        self.assertEqual(result["shape_only"], result["with_footprint"])
        self.assertEqual(result["shape_only"]["width"], 1)
        self.data["candidates"].reverse()
        self.assertEqual(self.replay()["with_footprint"]["width"], 2)

    def test_bad_routes_and_costs(self):
        for layers in (
            [],
            [[[0, 1]]],
            [[[0, 1]], [[0, 1], [2, 3]]],
            [[[0, 1]], [[2]]],
            [[[0, 1]], [[2, 2]]],
            [[[0, 1]], [[2, 8]]],
            [[[0, 1]], [[False, 2]]],
        ):
            with self.subTest(layers=layers), self.assertRaises(ValidationError):
                ExpertFootprintConfig(
                    **dict(
                        self.data,
                        candidates=[
                            self.data["candidates"][0],
                            dict(self.data["candidates"][1], layers=layers),
                        ],
                    )
                )
        for bad in (
            dict(expert_ms=float("nan")),
            dict(depth_ms=-1),
            dict(base_ms=0),
            dict(candidates=self.data["candidates"] * 2),
        ):
            with self.assertRaises(ValidationError):
                ExpertFootprintConfig(**dict(self.data, **bad))
