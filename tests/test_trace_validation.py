"""Inspect the verification receipt, not only a successful command exit."""

import unittest
from pathlib import Path

from scripts.trace_dependencies import commit, measure
from scripts.trace_validation import coverage_table, dependency_table, structure_table


class TraceValidationTest(unittest.TestCase):
    def test_absent_baseline_is_not_a_zero_and_lazy_edges_are_counted_once(self):
        files = {
            Path("draftfit/agent_traces/schema.py"): "",
            Path(
                "draftfit/agent_traces/parse.py"
            ): "from .schema import row\ndef f():\n from .schema import row",
            Path(
                "draftfit/application/trace_train.py"
            ): "from draftfit.agent_traces.parse import f",
        }
        table = dependency_table(measure({}), measure(files))
        self.assertIn("agent_traces | Before | Absent", table)
        self.assertIn("agent_traces | After | 2 | 3 | 1 | 1 | No", table)
        self.assertIn("Including shared modules | After | 3 | 4 | 2 | 1 | No", table)
        self.assertIn("| After | 1 | 2 | 0 | 0 | 0 |", structure_table({}, files))
        with self.assertRaisesRegex(ValueError, "revision"):
            commit("--help", Path(__file__).resolve().parents[1])

    def test_exact_threshold_and_weighting(self):
        def entry(covered, possible):
            return {
                "summary": dict(
                    num_statements=10,
                    covered_lines=10,
                    num_branches=possible,
                    covered_branches=covered,
                )
            }

        files = {
            "draftfit/agent_traces/input.py": entry(4, 5),
            "draftfit/application/trace_train.py": entry(96, 100),
        }
        table, passed = coverage_table(files, set(files))
        self.assertFalse(passed)
        self.assertIn("4/5 (80.00%)", table)
        self.assertIn("100/105 (95.24%)", table)
        files["draftfit/agent_traces/input.py"] = entry(5, 5)
        self.assertTrue(coverage_table(files, set(files))[1])
        files["draftfit/application/trace_train.py"] = entry(75, 95)
        self.assertFalse(coverage_table(files, set(files))[1])
        with self.assertRaisesRegex(ValueError, "Missing files"):
            coverage_table(files, set(files) | {"new.py"})
        for item in (entry(0, 0), entry(6, 5)):
            with self.assertRaises(ValueError):
                coverage_table(
                    {**files, "draftfit/agent_traces/input.py": item}, set(files)
                )
