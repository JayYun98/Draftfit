"""Public recipe behavior and integration boundaries."""

import json
import tempfile
import unittest
from pathlib import Path

from draftfit.research.config import PaperStudyConfig
from draftfit.research.runner import plan, run


class PaperRecipeTests(unittest.TestCase):
    def test_plan_and_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            config = PaperStudyConfig(
                method="paper_study", paper="2502.18779v2", output_dir=str(out)
            )
            self.assertEqual(plan(config)["execution"], "not-run")
            self.assertFalse(out.exists())
            result = run(config)
            self.assertAlmostEqual(result["result"]["value"], 0.8)
            self.assertEqual(json.loads((out / "result.json").read_text()), result)
            with self.assertRaises(FileExistsError):
                run(config)

    def test_withdrawal_and_unknown_version(self):
        from draftfit.research.studies import describe

        self.assertTrue(describe("2605.07230v1")["withdrawn_at_v2"])
        with self.assertRaises(ValueError):
            describe("2605.07230v2")

    def test_registry(self):
        from draftfit.research.studies import (
            modality_studies,
            reference_studies,
            resolve,
            training_studies,
        )

        groups = [reference_studies, training_studies, modality_studies]
        for group in groups:
            for paper, exercise in group.STUDIES.items():
                self.assertIs(resolve(paper)[1], exercise)
