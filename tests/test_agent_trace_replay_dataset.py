"""Trace export rows must be the exact windows consumed by offline capture."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from draftfit.agent_traces.replay_dataset import ReplayDataset, main
from draftfit.agent_traces.selection import write_examples
from draftfit.agent_traces.storage import CallSnapshot
from draftfit.agent_traces.trainer import train_dataset
from draftfit.algorithms.common.dflash_family_model import OnlineDSparkModel
from draftfit.artifacts import file_digest, save
from draftfit.data.prompt_builder import prepare_prompt_tasks
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.offline_capture.transformers import OfflineTransformersCapture
from draftfit.training.dspark_replay import _tiny_models


def call(session, ident, reply, **extra):
    return {
        "source": "pi",
        "session_id": session,
        "trace_id": "trace",
        "call_id": ident,
        "fidelity": "reconstructed",
        "messages": [{"role": "user", "content": "prompt " + session}],
        "response": {"role": "assistant", "content": reply},
        **extra,
    }


def prompts(path):
    return [
        task["payload"]
        for task in prepare_prompt_tasks(
            path,
            None,
            chat_template=None,
            max_length=24,
            is_preformatted=False,
            train_only_last_turn=False,
            cache_dir=None,
            cache_key=None,
            num_proc=None,
        )
    ]


class ReplayExportTest(unittest.TestCase):
    def test_bounded_team_replay_balances_after_excluding_holdout(self):
        _, tokenizer, _ = _tiny_models()
        split = {"train": ["a", "b"], "eval": ["other"], "test": ["held"]}
        rows = [
            call(
                s, str(i), "answer", provenance={"contributor": s if s == "a" else "b"}
            )
            for i, s in enumerate(("a", "held", "a", "other", "a", "b", "b"))
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            for calls in (rows, CallSnapshot(path)):
                data = ReplayDataset(calls, split)
                replayed = []
                for diag, windows in data.groups("train", tokenizer, 64, 3):
                    self.assertEqual(len(list(windows)), 1)
                    replayed.append(diag["call_id"])
                self.assertEqual(replayed, ["0", "5", "2"])

    def test_incomplete_lineage_snapshot_cannot_silently_drop_selected_sessions(self):
        rows = [call(name, name, "text") for name in ("a", "b", "c")]
        with self.assertRaisesRegex(ValueError, "cover all selected sessions"):
            ReplayDataset(rows, lineage_calls=rows[:2])

    def test_prepared_partitions_match_capture_and_preserve_filtered_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, tokenizer, config = _tiny_models()
            tokenizer.save_pretrained(root / "tokenizer")
            DSparkDraftModel(config).save_pretrained(root / "base")
            recipe = root / "recipe.json"
            recipe.write_text(
                json.dumps(
                    dict(
                        recipe="tiny-cpu",
                        base_draft="base",
                        max_length=24,
                        max_steps=3,
                        max_eval_steps=1,
                    )
                )
            )
            leading = call(
                "train",
                "z",
                "prefix",
                source="codex",
                provenance={"leading_text_event": True},
            )
            leading["response"]["tool_calls"] = [{"id": "tool"}]
            rows = [
                call("root", "root", ""),
                call("middle", "middle", "", parent_session_id="root"),
                call("leaf", "leaf", "test leaf", parent_session_id="middle"),
                leading,
                call("eval", "eval", "validation " * 8),
                call("train", "a", "long training answer " * 8),
                call("test-peer", "peer", "test peer"),
            ]
            all_path = root / "all-calls.jsonl"
            all_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            selected = root / "calls.jsonl"
            counts = write_examples(CallSnapshot(all_path), selected, tokenizer, 1)
            self.assertEqual(
                (counts["short_text"], counts["selected_before_tool"]), (2, 1)
            )
            ledger = {
                "train": ["train"],
                "eval": ["eval"],
                "test": ["root", "test-peer"],
            }

            captured, losses = [], []
            capture = OfflineTransformersCapture.capture
            forward = OnlineDSparkModel.forward

            def record_inputs(model, **args):
                captured.append(
                    {k: args[k][0].tolist() for k in ("input_ids", "loss_mask")}
                )
                return capture(model, **args)

            def record_loss(model, **args):
                result = forward(model, **args)
                losses.append(result[0].detach().item())
                return result

            with (
                patch.object(OfflineTransformersCapture, "capture", record_inputs),
                patch.object(OnlineDSparkModel, "forward", record_loss),
            ):
                dataset = ReplayDataset(
                    CallSnapshot(selected), ledger, CallSnapshot(all_path)
                )
                trained = train_dataset(dataset, str(recipe), root / "training")

            output = root / "export"
            args = [
                str(selected),
                str(output),
                "--tokenizer-dir",
                str(root / "tokenizer"),
                "--max-length",
                "24",
                "--max-train-windows",
                "3",
                "--max-eval-windows",
                "1",
            ]
            main(args)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["split"], trained["split"])
            self.assertEqual(manifest["split"]["test"], ["leaf", "test-peer"])
            self.assertEqual(
                manifest["split_history"]["test"],
                ["leaf", "middle", "root", "test-peer"],
            )
            train, valid, test = (
                prompts(output / f"{name}.jsonl") for name in ("train", "eval", "test")
            )
            self.assertEqual(manifest["windows"], dict(train=3, eval=1, test=2))
            self.assertEqual(train + valid, captured)

            def supervised(row):
                return tokenizer.decode(
                    [
                        t
                        for t, enabled in zip(
                            row["input_ids"], row["loss_mask"], strict=True
                        )
                        if enabled
                    ]
                )

            self.assertEqual(supervised(train[0]), "prefix")
            self.assertEqual(
                [supervised(row) for row in test], ["test leaf\n", "test peer\n"]
            )
            self.assertEqual(
                [row["call_id"] for row in trained["replay"]], ["z", "a", "eval"]
            )
            self.assertEqual([row["windows"] for row in trained["replay"]], [1, 2, 1])
            self.assertEqual(
                [row["processed_response_tokens"] for row in trained["replay"]],
                [6, 24, 12],
            )
            self.assertEqual(
                trained["metrics"]["train_loss"], (losses[0] + sum(losses[1:3]) / 2) / 2
            )
            self.assertEqual(trained["metrics"]["eval_loss"], losses[3])
            with self.assertRaises(FileExistsError):
                main(args)

            # Older batches hashed the selected calls but not filtered-out ancestors.
            legacy = dict(
                output=str(root / "training"),
                training=trained,
                selection=counts,
                snapshot_sha256=file_digest(selected),
            )
            save(root / "result.json", legacy)
            all_path.write_text("untrusted ancestor data")
            args[1] = str(root / "recovered")
            with self.assertRaisesRegex(ValueError, "--legacy-selection"):
                main(args)
            args.append("--legacy-selection")
            main(args)
            for role in ("train", "eval", "test"):
                self.assertEqual(
                    (root / "recovered" / f"{role}.jsonl").read_bytes(),
                    (output / f"{role}.jsonl").read_bytes(),
                )
            recovered = json.loads((root / "recovered/manifest.json").read_text())
            self.assertEqual(recovered["split_history"], manifest["split_history"])
            self.assertEqual(recovered["assignment_source"], "legacy_recorded_split")
            ledger = root / "training/session-split.json"
            save(
                root / "result.json",
                {**legacy, "split_history_sha256": file_digest(ledger)},
            )
            with self.assertRaisesRegex(ValueError, "legacy"):
                main(args)
