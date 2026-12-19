"""Measure the adapter and all migrated/shared product modules, including workers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.trace_dependencies import commit, measure, sources
from scripts.trace_validation import coverage_table, dependency_table, structure_table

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


def run_tests(root, inventory):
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

        if not tests:
            raise ValueError("No agent trace tests discovered.")
        run("run", "-m", "unittest", *tests, *SHARED, "tests.test_trace_validation")
        web = sorted(
            p.relative_to(root).as_posix()
            for p in (root / "tests/test_web").glob("test_trace*.py")
        )
        if not web:
            raise ValueError("No web trace tests discovered.")
        run("run", "-m", "pytest", "-q", *web)
        run("combine", tmp)
        report = Path(tmp) / "report.json"
        run("json", "-o", str(report), "--include=" + ",".join(sorted(inventory)))
        return json.loads(report.read_text())["files"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default="HEAD", help="Commit for the before column (default: HEAD)"
    )
    parser.add_argument("--markdown", type=Path, help="Write a new verification report")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.markdown and args.markdown.exists():
        parser.error("Choose a new report path.")
    try:
        base = commit(args.base, root)
        head = commit("HEAD", root)
    except ValueError as exc:
        parser.error(str(exc))
    candidate = dict(sources(None, root))
    inventory = {path.as_posix() for path in candidate}
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root
    )
    title = f"## Trace verification\n\nBase `{base}`; candidate `{head}`"
    if dirty:
        title += " (including local changes)"
    before = dict(sources(base, root))
    sections = [
        title,
        dependency_table(measure(before), measure(candidate)),
        structure_table(before, candidate),
    ]
    passed = False
    try:
        files = run_tests(root, inventory)
        if candidate != dict(sources(None, root)) or head != commit("HEAD", root):
            raise ValueError("Product sources changed during coverage.")
        table, passed = coverage_table(files, inventory)
        sections.append(table)
    except (ValueError, KeyError, subprocess.CalledProcessError):
        sections.append(
            "### Test coverage\n\n**Failed:** tests or measurement incomplete. See the validation log."
        )
        raise
    finally:
        report = "\n\n".join(sections) + "\n"
        print(report)
        if args.markdown:
            with args.markdown.open("x", encoding="utf-8") as output:
                output.write(report)
    if not passed:
        raise SystemExit(
            "Expected >80% line, branch and combined coverage in both scopes."
        )


if __name__ == "__main__":
    main()
