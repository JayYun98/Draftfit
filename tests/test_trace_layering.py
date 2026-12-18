"""The producer/dataset boundary must work even without a trainer installation."""

import ast
import os
import subprocess
import sys
import textwrap
import unittest
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

PACKAGE = "draftfit.agent_traces"


def imports(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        if isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), PACKAGE)
            for item in node.names:
                yield f"{parent}.{item.name}"


def check_dependencies(sources):
    graph = {}
    for name, source in sources.items():
        deps = set()
        for path in imports(source):
            if path == "draftfit.web" or path.startswith("draftfit.web."):
                raise ValueError(f"{name} imports web")
            if path.startswith(PACKAGE + "."):
                deps.add(path[len(PACKAGE) + 1 :].split(".")[0])
        graph[name] = deps.intersection(sources)
    forbidden = {
        "dataset": {"trainer", "engine", "serve", "batch"},
        "tokenization": {"trainer", "engine", "serve"},
        "invocation": {"formats", "trainer", "serve"},
        "decoder": {"engine", "serve", "evaluation"},
        "trainer": {"engine", "serve"},
    }
    reachable = {}
    for name in TopologicalSorter(graph).static_order():
        reachable[name] = graph[name].union(*(reachable[dep] for dep in graph[name]))
        invalid = reachable[name].intersection(forbidden.get(name, ()))
        if invalid:
            raise ValueError(f"{name} depends on {sorted(invalid)}")


class TraceLayeringTest(unittest.TestCase):
    def test_trace_dependency_boundaries(self):
        folder = Path(__file__).resolve().parents[1] / "draftfit" / "agent_traces"
        check_dependencies({p.stem: p.read_text() for p in folder.glob("*.py")})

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
                                        "draftfit.modeling", "draftfit.training", "draftfit.web")):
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
