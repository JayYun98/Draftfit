import math
import unittest
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from draftfit.research.config import load_recipe
from draftfit.research.papers.ssp_prefill.method import SSPPrefillConfig

RECIPE = (
    Path(__file__).resolve().parents[3] / "examples/configs/research/ssp-prefill.yaml"
)


class PrefillTests(unittest.TestCase):
    def setUp(self):
        self.data = load_recipe(str(RECIPE)).model_dump()

    def replay(self):
        return SSPPrefillConfig(**self.data).execute()

    def test_only_attention_changes(self):
        self.assertEqual(self.replay()["exit_depths"], [3, 5, 8])
        self.data["band"][0]["attention"] = [[[0.75, 0.25], [0.5, 0.25, 0.25]]]
        self.assertEqual(self.replay()["exit_depths"], [5, 3, 8])

    def test_vectorized_causal_gqa_reference(self):
        rng = np.random.default_rng(33266)
        for n, window in [(2, 1), (5, 5), (9, 3)]:
            # Two verification layers, two KV heads and six query heads.
            k, v, dk, dv = rng.normal(size=(4, 2, 2, n, 4))
            visible = np.arange(n - window + 1, n + 1)
            weights = rng.random((2, 6, window, n))
            weights *= np.arange(n) < visible[:, None]
            weights /= weights.sum(axis=-1, keepdims=True)
            self.data["band"] = [
                dict(
                    native_k=k[i].tolist(),
                    native_v=v[i].tolist(),
                    draft_k=dk[i].tolist(),
                    draft_v=dv[i].tolist(),
                    attention=[
                        [row[:end].tolist() for row, end in zip(head, visible)]
                        for head in weights[i]
                    ],
                )
                for i in range(2)
            ]
            error = sum(
                np.linalg.norm(draft - native, axis=-1)
                / np.sqrt((native**2).mean(axis=(-1, -2)) + self.data["epsilon"])[
                    ..., None
                ]
                for native, draft in [(k, dk), (v, dv)]
            )
            scaled = weights * visible[:, None] * error.repeat(3, axis=1)[:, :, None, :]
            expected = scaled.max(axis=(0, 1, 2))[:-1]
            self.data["threshold"] = float(expected.mean()) * 0.95
            result = self.replay()
            np.testing.assert_allclose(result["nonfinal_scores"], expected, rtol=1e-12)
            self.assertEqual(
                result["exit_depths"],
                np.where(expected <= self.data["threshold"], 4, 5).tolist() + [8],
            )

    def test_threshold_tie_zero_rms_and_last_position(self):
        self.data.update(epsilon=0.25, threshold=1.0, conservative_depth=3)
        layer = self.data["band"][0]
        layer.update(
            native_k=[[[0], [0]]],
            draft_k=[[[0.5], [9]]],
            native_v=[[[0], [0]]],
            draft_v=[[[0], [9]]],
            attention=[[[0.5, 0.5]]],
        )
        self.assertEqual(self.replay()["routes"], ["aggressive", "full"])
        self.data["threshold"] = 0
        self.assertEqual(self.replay()["routes"], ["conservative", "full"])
        for key in ("native_k", "draft_k", "native_v", "draft_v"):
            layer[key] = [[[0]]]
        layer["attention"] = [[[1]]]
        self.assertEqual(
            self.replay(), dict(nonfinal_scores=[], routes=["full"], exit_depths=[8])
        )

    def test_nonzero_rms_tie_and_adjacent_threshold(self):
        for power in (0, 512, -536):
            with self.subTest(power=power):
                scale = math.ldexp(1.0, power)
                self.data.update(epsilon=math.ldexp(0.5, 2 * power), threshold=1.0)
                layer = self.data["band"][0]
                layer.update(
                    native_k=[[[4 * scale], [scale]]],
                    draft_k=[[[7 * scale], [scale]]],
                    native_v=[[[1], [1]]],
                    draft_v=[[[1], [1]]],
                    attention=[[[0.5, 0.5]]],
                )
                # RMS and the error norm are both 3 times the scale.
                self.assertEqual(self.replay()["nonfinal_scores"], [1.0])
                self.assertEqual(self.replay()["exit_depths"], [3, 8])
                self.data["threshold"] = math.nextafter(1.0, 0.0)
                self.assertEqual(self.replay()["exit_depths"], [5, 8])

    def test_reject_misaligned_inputs(self):
        for bad in (
            dict(epsilon=0),
            dict(threshold=float("nan")),
            dict(anchor_depth=5),
            dict(full_depth=5),
        ):
            with self.assertRaises(ValidationError):
                SSPPrefillConfig(**dict(self.data, **bad))
        for bad in (
            dict(native_v=[[[0]]]),
            dict(draft_k=[[[0], [1], [1, 2]]]),
            dict(attention=[[[0, 1]]]),
            dict(attention=[[[0.5, 0.2, 0.1]]]),
            dict(attention=[[[1, 0, 0]], [[1, 0], [1, 0, 0]]]),
        ):
            with self.assertRaises(ValidationError):
                SSPPrefillConfig(
                    **dict(self.data, band=[dict(self.data["band"][0], **bad)])
                )
