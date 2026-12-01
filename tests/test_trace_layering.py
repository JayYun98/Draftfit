"""The producer/dataset boundary must work even without a trainer installation."""

import os
import subprocess
import sys
import textwrap
import unittest


class TraceLayeringTest(unittest.TestCase):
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
