"""The producer/dataset boundary must work even without a trainer installation."""

import ast
import os
import subprocess
import sys
import textwrap
import unittest
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from scripts.trace_dependencies import ADAPTER as PACKAGE
from scripts.trace_dependencies import dependency_graph, imports, sources

# These compatibility modules only forward the public Python/module entry points.
FORWARDS = {
    "trainer": {"trace_training.train_batch", "trace_training.train_dataset"},
    "batch": {"trace_batch.main"},
    "evaluation": {"trace_evaluation.main"},
}
EXECUTION = (
    "training",
    "modeling",
    "algorithms",
    "offline_capture",
    "runtime",
    "export",
    "inference",
)


def _inside(name, prefix):
    return name == prefix or name.startswith(prefix + ".")


def check_import(name, path):
    if _inside(path, "draftfit.web"):
        raise ValueError(f"{name} imports web")
    if _inside(path, "draftfit.application") and path.removeprefix(
        "draftfit.application."
    ) not in FORWARDS.get(name, ()):
        raise ValueError(f"{name} imports an application workflow: {path}")
    forbidden = ("torch", "safetensors", *(f"draftfit.{scope}" for scope in EXECUTION))
    if any(_inside(path, module) for module in forbidden):
        raise ValueError(f"{name} imports execution code: {path}")
    if _inside(path, "transformers") and path != "transformers.AutoTokenizer":
        raise ValueError(f"{name} imports a model: {path}")


def check_core(module, source):
    for path in imports(source, module.rpartition(".")[0]):
        if any(
            _inside(path, key) for key in (PACKAGE, "draftfit.web")
        ) or path.startswith("draftfit.application.trace_"):
            raise ValueError(f"{module} imports adapter: {path}")


def check_dependencies(sources):
    graph = {}
    for name, source in sources.items():
        deps = set()
        package = (PACKAGE + "." + name).rpartition(".")[0]
        for path in imports(source, package):
            check_import(name, path)
            if path.startswith(PACKAGE + "."):
                deps.add(path[len(PACKAGE) + 1 :].split(".")[0])
        if name in FORWARDS and any(
            isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            for n in ast.walk(ast.parse(source))
        ):
            raise ValueError(f"{name} defines implementation in a compatibility module")
        graph[name] = deps.intersection(sources)
    forbidden = {
        "dataset": {"engine", "serve"},
        "tokenization": {"engine", "serve"},
        "invocation": {"formats", "serve"},
    }
    reachable = {}
    for name in TopologicalSorter(graph).static_order():
        reachable[name] = graph[name].union(*(reachable[dep] for dep in graph[name]))
    for name in sources:
        invalid = reachable[name].intersection(
            set(forbidden.get(name, ())) | FORWARDS.keys()
        )
        if invalid:
            raise ValueError(f"{name} depends on {sorted(invalid)}")


class TraceLayeringTest(unittest.TestCase):
    def test_trace_dependency_boundaries(self):
        root = Path(__file__).resolve().parents[1]
        folder = root / "draftfit" / "agent_traces"
        files = {
            p.relative_to(folder)
            .with_suffix("")
            .as_posix()
            .replace("/", "."): p.read_text()
            for p in folder.rglob("*.py")
        }
        check_dependencies(files)
        for name in EXECUTION + ("data", "assets"):
            for p in (root / "draftfit" / name).rglob("*.py"):
                module = (
                    p.relative_to(root).with_suffix("").as_posix().replace("/", ".")
                )
                check_core(module, p.read_text())
        check_core("draftfit.artifacts", (root / "draftfit/artifacts.py").read_text())
        graph = dependency_graph(dict(sources(None, root)))
        TopologicalSorter(graph).prepare()

    def test_dependency_counts_include_package_exports_and_relative_imports_once(self):
        graph = dependency_graph(
            {
                Path("draftfit/assets/__init__.py"): "from .paths import find",
                Path("draftfit/assets/paths.py"): "",
                Path(
                    "draftfit/training/replay.py"
                ): "from ..assets import asset_root\nimport draftfit.assets",
            }
        )
        self.assertEqual(
            graph,
            {
                "draftfit.assets": {"draftfit.assets.paths"},
                "draftfit.assets.paths": set(),
                "draftfit.training.replay": {"draftfit.assets"},
            },
        )

    def test_import_boundary_rejects_adapter_execution_and_reverse_imports(self):
        for source in (
            "from .. import training",
            "from torch import optim",
            "import draftfit.inference as decoder",
            "def write():\n    from ..export.to_hf import export_to_hf",
            "from transformers import AutoModel",
            "from draftfit.application import trace_serving",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                check_dependencies({"engine": source})
        for source in (
            "from draftfit import agent_traces",
            "from ..agent_traces import engine",
            "def run():\n    import draftfit.application.trace_batch",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                check_core("draftfit.training.replay", source)
        with self.assertRaisesRegex(ValueError, "compatibility"):
            check_dependencies({"trainer": "def train(): pass"})
        check_dependencies(
            {
                "tokens": "from transformers import AutoTokenizer",
                "client": "from .tokens import prepare",
            }
        )
        check_core(
            "draftfit.training.replay",
            "from draftfit.export.to_hf import save_hf_draft",
        )

    def test_indirect_dependencies_cycles_and_lazy_web_imports_fail(self):
        with self.assertRaisesRegex(ValueError, "dataset depends on .*trainer"):
            check_dependencies(
                {
                    "dataset": "from . import codec",
                    "codec": "import draftfit.agent_traces.trainer as t",
                    "trainer": "",
                }
            )
        with self.assertRaises(CycleError):
            check_dependencies({"a": "from .b import read", "b": "from . import a"})
        with self.assertRaisesRegex(ValueError, "imports web"):
            check_dependencies({"decoder": "def load():\n    from ..web import app"})

    def test_importing_web_as_a_package_is_also_forbidden(self):
        for source in (
            "import draftfit.web",
            "from draftfit import web",
            "from .. import web",
        ):
            with (
                self.subTest(source=source),
                self.assertRaisesRegex(ValueError, "imports web"),
            ):
                check_dependencies({"decoder": source})

    def test_data_only_commands_can_run_when_training_imports_are_unavailable(self):
        script = """
            import importlib.abc
            import sys
            import tempfile
            from pathlib import Path

            class NoTraining(importlib.abc.MetaPathFinder):
                def find_spec(self, name, *args):
                    if name.startswith(("draftfit.agent_traces.trainer", "draftfit.agent_traces.batch",
                                        "draftfit.modeling", "draftfit.training", "draftfit.web",
                                        "draftfit.inference", "draftfit.export", "torch", "transformers")):
                        raise RuntimeError("training dependency: " + name)

            sys.meta_path.insert(0, NoTraining())
            from draftfit.agent_traces.collector import refresh_sources
            from draftfit.agent_traces.dataset import prepare_snapshot
            from draftfit.agent_traces.sources import read_calls
            from draftfit.agent_traces.selection import write_examples
            fixture = Path("examples/data/agent_traces/message-trace.json")
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                sources = [{"kind": "transcript", "path": str(fixture)}]
                refresh_sources(sources)
                ds = prepare_snapshot(sources, folder)
                assert len(list(ds.calls)) == ds.summary["call_count"] == 2
                report = write_examples(read_calls("transcript", fixture), folder/"out", None, 1)
                assert report["selected"] == 2
            from draftfit.cli import main
            main(["trace", "inspect", "--source", "transcript", str(fixture)])
            # Negative control: the import guard really does reject a training dependency.
            try:
                import draftfit.agent_traces.trainer
            except RuntimeError as exc:
                assert "training dependency" in str(exc)
            else:
                raise AssertionError("training dependency guard was bypassed")
        """
        subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            check=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
