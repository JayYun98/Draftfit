import itertools
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

from draftfit.research.config import load_recipe
from draftfit.research.papers.expert_placement.method import ExpertPlacementConfig

RECIPE = (
    Path(__file__).resolve().parents[3]
    / "examples/configs/research/expert-placement.yaml"
)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.data = load_recipe(str(RECIPE)).model_dump()

    def replay(self):
        return ExpertPlacementConfig(**self.data).execute()

    def test_evaluation_cannot_change_the_plan(self):
        result = self.replay()
        self.assertEqual(result["profile_means"], [7, 3, 4.5])
        self.assertEqual(result["smallest_union"]["mean_experts_per_pass"], 3)
        layers = self.data["evaluation"][0]["layers"]
        layers[0], layers[1] = layers[1], layers[0]
        shifted = self.replay()
        self.assertEqual(shifted["smallest_union"]["offloaded_layers"], [1])
        self.assertEqual(shifted["smallest_union"]["mean_experts_per_pass"], 7)
        self.assertEqual(shifted["first"]["mean_experts_per_pass"], 3)

    def test_exhaustive_subsets_and_bitmask_counts(self):
        rng = random.Random(47734)

        def passes(n, prefix):
            rows = []
            counts = [0] * 6
            for i in range(n):
                layers = []
                for j in range(6):
                    mask = 0
                    layer = [rng.sample(range(8), 2) for _ in range(4)]
                    for token in layer:
                        for expert in token:
                            mask |= 1 << expert
                    counts[j] += mask.bit_count()
                    layers.append(layer)
                rows.append(dict(prompt_id=prefix + str(i // 2), layers=layers))
            return rows, counts

        for _ in range(10):
            self.data["profile"], costs = passes(5, "p")
            self.data["evaluation"], held = passes(3, "e")
            for k in range(7):
                self.data["offload_layers"] = k
                result = self.replay()
                best = min(
                    itertools.combinations(range(6), k),
                    key=lambda subset: sum(costs[i] for i in subset),
                )
                self.assertEqual(
                    sorted(result["smallest_union"]["offloaded_layers"]), list(best)
                )
                for policy, indices in [
                    ("first", range(k)),
                    ("last", range(6 - k, 6)),
                    ("smallest_union", best),
                ]:
                    mean = sum(held[i] for i in indices) / 3
                    self.assertEqual(result[policy]["mean_experts_per_pass"], mean)
                    self.assertEqual(
                        result[policy]["mean_experts_per_offloaded_layer"],
                        mean / k if k else None,
                    )

    def test_router_probe_crosses_the_profile_boundary(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "draftfit.research.papers.expert_placement.probe"],
            text=True,
            timeout=90,
        )
        results = json.loads(raw)
        for state in ("initial", "step_100"):
            a, b = (results[state][split] for split in ("forward", "swapped"))
            self.assertEqual(a["profile_means"], b["evaluation_means"])
            self.assertEqual(b["profile_means"], a["evaluation_means"])
            for split in (a, b):
                self.assertTrue(all(2 <= x <= 8 for x in split["profile_means"]))
                selected = split["smallest_union"]["offloaded_layers"]
                self.assertEqual(len(set(selected)), 2)
                self.assertEqual(
                    sum(split["profile_means"][i] for i in selected),
                    sum(sorted(split["profile_means"])[:2]),
                )

    def test_invalid_trace_and_budget(self):
        for key, value in [
            ("experts_per_layer", 7),
            ("offload_layers", 4),
            ("offload_layers", True),
            ("profile", []),
            ("evaluation", self.data["profile"]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValidationError):
                ExpertPlacementConfig(**{**self.data, key: value})
        for layer in [[[1, 1]] * 4, [[0]] * 4, [[0, 1]] * 3, [[-1, 1]] * 4]:
            self.data["evaluation"][0]["layers"][1] = layer
            with self.subTest(layer=layer), self.assertRaises(ValidationError):
                self.replay()
