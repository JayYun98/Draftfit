"""Move an inference-only export without a producer workspace."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from draftfit.agent_traces.recipes import REVISION, TARGET
from draftfit.agent_traces.storage import checkpoint_digest, save
from tests.test_agent_trace_serving import cli


class TeamDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.batch = self.root / "private"
        self.bundle = self.root / "share"
        self.export = self.batch / "training/checkpoint"
        self.export.mkdir(parents=True)
        (self.batch / "calls.jsonl").write_text("private-session")
        (self.export / "model.safetensors").write_bytes(b"inert-weights")
        (self.export / "notes.txt").write_text("private-session")
        save(
            self.export / "config.json",
            dict(
                architectures=["DSparkDraftModel"],
                speculators_target_model_path=TARGET,
                speculators_target_revision=REVISION,
            ),
        )
        self.digest = checkpoint_digest(self.export)
        save(
            self.batch / "result.json",
            dict(
                training=dict(
                    profile="qwen3-4b-dspark",
                    target=TARGET,
                    target_revision=REVISION,
                    checkpoint=str(self.export),
                    device="cuda",
                    split={"train": ["private-session"]},
                ),
                output=str(self.export.parent),
                checkpoint_sha256=self.digest,
            ),
        )

    def publish(self):
        return cli("bundle", "--batch", self.batch, "--output", self.bundle)

    def test_recipient_needs_no_producer_files_or_training_metadata(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            cli(
                "bundle",
                "--batch",
                self.batch,
                "--output",
                self.bundle,
                "--expect-draft",
                "b" * 64,
            )
        self.assertFalse(self.bundle.exists())
        published = self.publish()
        self.assertEqual(published["draft_sha256"], self.digest)
        self.assertEqual(
            {p.name for p in self.bundle.iterdir()},
            {"config.json", "model.safetensors", "bundle.json"},
        )
        manifest = (self.bundle / "bundle.json").read_text()
        self.assertNotIn("private-session", manifest)
        self.assertNotIn(str(self.root), manifest)
        self.batch.rename(self.root / "unavailable")
        moved = self.bundle.rename(self.root / "new machine")
        with patch(
            "draftfit.agent_traces.installation._installed_python",
            return_value=["python"],
        ):
            dest = self.root / "local"
            result = cli(
                "install",
                "--bundle",
                moved,
                "--expect-draft",
                self.digest,
                "--device",
                "mps",
                "--output",
                dest,
            )
        self.assertEqual(result["device"], "mps")
        command = (dest / "serve").read_text()
        self.assertIn("--bundle", command)
        self.assertIn(str(moved), command)
        self.assertIn(self.digest, command)
        self.assertNotIn(str(self.batch), command)

    def test_recipient_rejects_unpinned_or_changed_files_before_install(self):
        self.publish()
        dest = self.root / "local"

        def rejected(*args):
            with (
                patch(
                    "draftfit.agent_traces.installation._installed_python",
                    return_value=["python"],
                ),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli(
                    "install",
                    "--bundle",
                    self.bundle,
                    "--output",
                    dest,
                    "--device",
                    "mps",
                    *args,
                )
            self.assertFalse(dest.exists())

        rejected()
        rejected("--expect-draft", "0" * 64)
        pin = ["--expect-draft", self.digest]
        stray = self.bundle / "calls.jsonl"
        stray.touch()
        rejected(*pin)
        stray.unlink()
        manifest = self.bundle / "bundle.json"
        data = manifest.read_bytes()
        save(manifest, {**json.loads(data), "target_revision": "latest"})
        rejected(*pin)
        manifest.write_bytes(data)
        weights = self.bundle / "model.safetensors"
        weights.unlink()
        weights.symlink_to(self.export / weights.name)
        rejected(*pin)
        weights.unlink()
        weights.write_bytes(b"other")
        rejected(*pin)

    def test_no_partial_delivery_from_a_corrupt_source_or_tiny_target(self):
        (self.export / "model.safetensors").write_bytes(b"broken")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.publish()
        self.assertFalse(self.bundle.exists())
        cpu = self.root / "tiny"
        cli(
            "train",
            "--recipe",
            "tiny-cpu",
            "--source",
            "transcript",
            "examples/data/agent_traces/three-sessions.jsonl",
            "--output",
            cpu,
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli("bundle", "--batch", cpu, "--output", self.bundle)
        self.assertFalse(self.bundle.exists())
