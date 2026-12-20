"""Native-only trace rows must survive the ordinary pretokenized training entry point."""

import json
import tempfile
import unittest
from pathlib import Path

from draftfit.agent_traces.invocations import export_invocations
from draftfit.data.prompt_builder import prepare_prompt_tasks

TARGET = {"model": "fixture", "revision": "abc", "vocab_size": 64}
ROW = {
    "root_id": "root1",
    "session_id": "s1",
    "request_id": "r1",
    "invocation_id": "call",
    "attempt_id": "a1",
    "finished": True,
    "error": None,
    "finish_reason": "stop",
    "target_identity": TARGET,
    "prompt_token_ids": [11, 12, 13],
    "completion_token_ids": [14, 15],
}


class NativeInvocations(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.output = root / "training"
        self.policy = root / "policy.json"
        self.policy.write_text(
            json.dumps(
                {
                    "root_splits": {"root1": "train", "root2": "dev"},
                    "max_length": 12,
                    "target_identity": TARGET,
                }
            )
        )
        self.source = root / "capture.jsonl"

    def prepare(self, *rows):
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return export_invocations(self.source, self.policy, self.output)

    def test_retry_and_subagent_never_leak_dev_into_train(self):
        second = {
            **ROW,
            "root_id": "root2",
            "session_id": "child",
            "request_id": "r2",
            "outputs": {"0": {"token_ids": [30, 31]}},
        }
        del second["completion_token_ids"]
        counts = self.prepare(ROW, ROW, second)["counts"]
        self.assertEqual(counts, {"train": 1, "dev": 1, "test": 0})
        for filename, generated in (("train", [14, 15]), ("eval", [30, 31])):
            (task,) = prepare_prompt_tasks(
                self.output / (filename + ".jsonl"),
                None,
                chat_template=None,
                max_length=12,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=None,
            )
            self.assertEqual(
                task["payload"],
                {"input_ids": [11, 12, 13, *generated], "loss_mask": [0, 0, 0, 1, 1]},
            )
        with self.assertRaises(FileExistsError):
            self.prepare(ROW)

    def test_declared_vocabulary_bounds_every_native_token(self):
        nested = {k: v for k, v in ROW.items() if k != "completion_token_ids"}
        for row in (
            {**ROW, "prompt_token_ids": [64]},
            {**ROW, "completion_token_ids": [4, 64]},
            {**nested, "outputs": {"0": {"token_ids": [4, 64]}}},
            {**nested, "outputs": {"0": {"token_ids": [4, 63], "index": False}}},
        ):
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    self.prepare(row)
                self.assertFalse(self.output.exists())
        self.prepare({**ROW, "completion_token_ids": [0, 63]})

    def test_invalid_vocabulary_in_policy_is_not_ignored(self):
        policy = json.loads(self.policy.read_text())
        for size in (True, 0, 2**31 + 1, "64"):
            target = {**TARGET, "vocab_size": size}
            self.policy.write_text(json.dumps({**policy, "target_identity": target}))
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    self.prepare({**ROW, "target_identity": target})
                self.assertFalse(self.output.exists())

    def test_bad_row_aborts_the_entire_export(self):
        for invalid in (
            {"target_identity": {"model": "other"}},
            {"split": "dev"},
            {"finished": False},
            {"error": "cancelled"},
            {"finish_reason": "length"},
            {"prompt_token_ids": [True]},
            {"completion_token_ids": [4]},
            {"completion_token_ids": [4, 9]},
            {"prompt_token_ids": [5] * 10},
            {"outputs": {"0": {"token_ids": [1, 2]}}},
            {"root_id": "root2", "request_id": "r2"},
            {"attempt_id": "changed"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.prepare(ROW, {**ROW, **invalid})
            self.assertFalse(self.output.exists())
