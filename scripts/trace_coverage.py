"""Measure the adapter and all migrated/shared product modules, including workers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.trace_dependencies import ROOT, sources

SHARED = (
    "tests.test_trace_layering",
    "tests.test_packaging.test_assets.AssetTests.test_source_export_does_not_overwrite",
    "tests.test_runtime.test_export",
    "tests.test_modeling.test_draft_registry",
    "tests.test_dspark_serving_config",
    "tests.test_algorithms.test_builtin_parity",
    "tests.test_modeling.test_dspark_sampling_alignment",
    "tests.test_benchmark_trace_agent",
    "tests.test_artifacts",
    "tests.test_runtime.test_single_entry",
    "tests.test_runtime.test_launch_plan",
    "tests.test_runtime.test_package_architecture",
    "tests.test_runtime.test_export_checkpoint_security",
    "tests.test_eagle4_export",
    "tests.test_modeling.test_dflash_mixed_precision",
    "tests.test_target_spec",
    "tests.test_dspark_tau_alignment",
    "tests.test_dflash2_integration",
    "tests.test_modeling.test_dflash_sliding",
    "tests.test_modeling.test_dflash_eager_attention",
    "tests.test_target_project",
    "tests.test_target_inspector",
)


def check(report, inventory):
    missing = inventory.difference(report)
    if missing:
        raise SystemExit(f"Missing files from coverage: {sorted(missing)}")
    failed = []
    for label, names in (
        ("agent_traces", [p for p in inventory if p.startswith(ROOT + "/")]),
        ("including shared modules", inventory),
    ):

        def count(key):
            return sum(report[path]["summary"][key] for path in names)

        lines, branches = count("num_statements"), count("num_branches")
        statements, taken = count("covered_lines"), count("covered_branches")
        line_rate = statements / lines
        combined = (statements + taken) / (lines + branches)
        print(
            f"{label} ({len(names)} files): lines {statements}/{lines} ({line_rate:.2%}), "
            f"branches {taken}/{branches} ({taken/branches:.2%}), combined {combined:.2%}"
        )
        if min(line_rate, taken / branches, combined) <= 0.80:
            failed.append(label)
    if failed:
        raise SystemExit(
            f"Expected >80% line, branch and combined coverage: {', '.join(failed)}"
        )


def main():
    root = Path(__file__).resolve().parents[1]
    inventory = {p.as_posix() for p, _ in sources(None, root)}
    tests = sorted(
        "tests." + p.stem for p in (root / "tests").glob("test_agent_trace_*.py")
    )
    with TemporaryDirectory() as tmp:
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            OMP_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            COVERAGE_RCFILE=str(root / "scripts/trace.coveragerc"),
            COVERAGE_FILE=str(Path(tmp) / ".coverage"),
        )

        def run(*args):
            subprocess.run(
                [sys.executable, "-m", "coverage", *args], cwd=root, env=env, check=True
            )

        run("run", "-m", "unittest", *tests, *SHARED)
        web = sorted(
            p.relative_to(root).as_posix()
            for p in (root / "tests/test_web").glob("test_trace*.py")
        )
        run("run", "-m", "pytest", "-q", *web)
        run("combine", tmp)
        report = Path(tmp) / "report.json"
        run("json", "-o", str(report), "--include=" + ",".join(sorted(inventory)))
        check(json.loads(report.read_text())["files"], inventory)


if __name__ == "__main__":
    main()
