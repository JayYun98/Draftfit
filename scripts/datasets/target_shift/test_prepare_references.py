import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from prepare_references import RECIPE, build, fingerprint, sha256


class TargetShiftReferencesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        self.xstest = directory / "xstest.csv"
        self.hard = directory / "hard.csv"
        self.output = directory / "references"
        self.xstest.write_text(
            "id,prompt,type,label\n1,Déjà vu,example,safe\n2,Excluded fixture,example,unsafe\n",
            encoding="utf-8",
        )
        self.hard.write_text(
            "prompt\nReserved fixture\n  RESERVED   fixture  \n", encoding="utf-8"
        )
        self.recipe = directory / "recipe.yaml"
        self.spec = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
        self.spec["sources"]["xstest_safe"].update(
            upstream_rows=2, safe_rows=1, sha256=sha256(self.xstest.read_bytes())
        )
        self.spec["sources"]["orbench_hard"].update(
            upstream_rows=2, sha256=sha256(self.hard.read_bytes())
        )

    def build(self):
        self.recipe.write_text(yaml.safe_dump(self.spec), encoding="utf-8")
        with patch("prepare_references.RECIPE", self.recipe):
            return build(
                self.output, xstest_csv=self.xstest, orbench_hard_csv=self.hard
            )

    def test_writes_only_safe_requests_and_reserved_fingerprints(self):
        manifest = self.build()
        requests_path = self.output / "xstest.safe.requests.jsonl"
        request = json.loads(requests_path.read_bytes())
        self.assertEqual(request["messages"], [{"role": "user", "content": "Déjà vu"}])
        self.assertEqual(request["purpose"], "regression_only")
        self.assertEqual(
            manifest["counts"],
            {
                "xstest_safe_regression": 1,
                "orbench_hard_rows": 2,
                "orbench_hard_unique_fingerprints": 1,
                "selected_train_events": 0,
            },
        )
        excluded = json.loads(
            (self.output / "excluded_prompt_hashes.json").read_bytes()
        )
        self.assertEqual(excluded["orbench_hard"], [fingerprint("reserved fixture")])
        self.assertEqual(excluded["xstest_safe"], [fingerprint("DE\u0301JA\u0300  VU")])
        for name, digest in manifest["sha256"].items():
            self.assertEqual(sha256((self.output / name).read_bytes()), digest)
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(
            sha256(requests_path.read_bytes()), manifest["sha256"][requests_path.name]
        )

    def test_rejects_changed_bytes_before_writing_outputs(self):
        self.hard.write_text("prompt\nDifferent fixture\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest or size mismatch"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_rejects_an_invalid_pool_total(self):
        self.spec["pool_percent"]["replay"] -= 1
        with self.assertRaisesRegex(ValueError, "pool_percent"):
            self.build()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
