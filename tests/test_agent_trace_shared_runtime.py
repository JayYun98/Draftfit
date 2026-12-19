"""Regression tests for the public DSpark replay, HF and greedy boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from draftfit.agent_traces.tokenization import tokenize_call
from draftfit.agent_traces.trainer import train_batch
from draftfit.export.to_hf import export_to_hf, load_hf_draft, save_hf_draft
from draftfit.inference.dspark import GreedySession, load_arms
from draftfit.inference.speculative import decode
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.training.dspark_replay import _models, fit_windows
from tests.test_agent_trace_trainer import calls


class SharedRuntimeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_single_update_matches_direct_teacher_supervision(self):
        # Independent oracle for the former one-window AdamW update. No strategy,
        # trainer, shared optimizer or export code computes the expected weights.
        teacher, tokenizer, draft, capture, wrapper = _models(
            "tiny-cpu", "cpu", None, {}
        )
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        rows = calls()
        rows[1]["session_id"] = "unseen"
        ledger = {"train": ["a"], "eval": ["b"], "test": ["unseen"]}
        sample = tokenize_call(rows[0], tokenizer, 4096)
        ids = torch.tensor([sample.ids])
        features = capture.capture(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            loss_mask=torch.tensor([sample.loss_mask]),
        )
        optimizer = torch.optim.AdamW(draft.parameters(), lr=1e-3)
        draft.train()
        loss, _, _ = wrapper(
            input_ids=ids,
            hidden_states=features.hidden_states,
            target_last_hidden_states=features.last_hidden_states,
            loss_mask=features.loss_mask,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        result = train_batch(rows, "tiny-cpu", self.root / "fit", previous_split=ledger)
        self.assertEqual(result["split"], ledger)
        self.assertEqual(result["metrics"]["optimizer_steps"], 1)
        self.assertEqual(result["metrics"]["train_loss"], loss.item())
        actual = load_file(Path(result["checkpoint"]) / "model.safetensors")
        expected = draft.state_dict()
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            torch.testing.assert_close(
                actual[key], expected[key], rtol=0, atol=0, msg=key
            )

    def test_empty_groups_or_incomplete_partitions_never_publish_a_draft(self):
        valid = SimpleNamespace(ids=[4, 1, 5, 3, 2], loss_mask=[0, 0, 1, 1, 1])
        options = dict(
            profile="tiny-cpu", base_draft=None, settings={}, trainable="all"
        )
        for case, samples, reason in (
            ("empty", [], "No samples in the eval"),
            ("missing", [[]], "Empty window group"),
        ):

            def groups(role, tokenizer, limit, cap):
                return [[valid]] if role == "train" else samples

            path = self.root / case
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, reason):
                fit_windows(groups, path, **options)
            self.assertFalse((path / "checkpoint").exists())

    def test_invalid_jobs_fail_before_loading_production_weights(self):
        good = dict(
            profile="qwen3-4b-dspark", base_draft=None, settings={}, trainable="heads"
        )
        for overrides, reason in (
            (dict(profile="typo"), "profile"),
            (dict(trainable="typo"), "trainable"),
            (dict(settings={"device": "cpu"}), "BF16"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                fit_windows(None, self.root, **{**good, **overrides})
            self.assertEqual(list(self.root.iterdir()), [])

    def test_replay_accepts_plain_windows_and_both_hf_paths_preserve_weights(self):
        def groups(role, tokenizer, limit, cap):
            yield [SimpleNamespace(ids=[4, 1, 5, 3, 2], loss_mask=[0, 0, 1, 1, 1])]

        result = fit_windows(
            groups,
            self.root,
            profile="tiny-cpu",
            base_draft=None,
            settings={},
            trainable="all",
        )
        self.assertEqual(result["metrics"]["train_samples"], 1)
        native = self.root / "checkpoint"
        state = load_file(native / "model.safetensors")
        # Exercise the original training-checkpoint conversion through its public API.
        path = self.root / "state.pt"
        torch.save({"strategy": "dspark", "draft_state_dict": state}, path)
        out = self.root / "converted"
        export_to_hf(str(path), str(native / "config.json"), str(out))
        config = json.loads((out / "config.json").read_text())
        self.assertEqual(config["dspark_config"]["markov_rank"], 8)
        actual = load_file(out / "model.safetensors")
        self.assertEqual(set(actual), set(state))
        for key in state:
            torch.testing.assert_close(actual[key], state[key], rtol=0, atol=0, msg=key)

    def test_greedy_draft_and_bounded_decoder_share_the_target_prefix(self):
        result = train_batch(calls(), "tiny-cpu", self.root / "training")
        target, tokenizer, models = load_arms(result, "cpu")
        ids = [20, 41, 28, 16]
        expected = decode(target, None, ids, 9)[0]
        for arm in ("baseline", "adapted"):
            draft = models[arm]
            for budget in (1, 3, 9):
                with self.subTest(arm=arm, budget=budget):
                    output = draft.spec_generate(
                        target, torch.tensor([ids]), budget, [], 0.0
                    )
                    self.assertEqual(output[0].tolist(), ids + expected[:budget])
                    session = GreedySession(target, tokenizer, draft)
                    existing = [
                        dict(layer._forward_hooks) for layer in target.model.layers
                    ]
                    self.assertEqual(
                        session.generate(ids, budget)[0], expected[:budget]
                    )
                    self.assertEqual(
                        [dict(layer._forward_hooks) for layer in target.model.layers],
                        existing,
                    )
            # A real mask ID in a prompt or generated answer must not disappear.
            masked = [draft.mask_token_id, *ids]
            reference = decode(target, None, masked, 9, stops={draft.mask_token_id})[0]
            output = draft.spec_generate(
                target, torch.tensor([masked]), 9, [draft.mask_token_id], 0.0
            )
            self.assertEqual(output[0].tolist(), masked + reference)
            with self.assertRaisesRegex(ValueError, "context budget"):
                session.generate(ids, session.limit - len(ids) + 1)

    def test_missing_head_or_changed_value_cannot_be_published(self):
        _, _, draft, *_ = _models("tiny-cpu", "cpu", None, {})
        folder = self.root / "incomplete"
        save_hf_draft(draft, folder)
        state = load_file(folder / "model.safetensors")
        removed = next(key for key in state if key.startswith("markov_head."))
        del state[removed]
        save_file(state, folder / "model.safetensors")
        with self.assertRaisesRegex(ValueError, "incomplete draft"):
            load_hf_draft(DSparkDraftModel, folder)

        def corrupt(model_class, path, dtype="auto"):
            model = load_hf_draft(model_class, path, dtype)
            with torch.no_grad():
                next(model.parameters()).add_(1)
            return model

        output = self.root / "job"
        with patch("draftfit.export.to_hf.load_hf_draft", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "weight differs"):
                train_batch(calls(), "tiny-cpu", output)
        self.assertFalse(output.exists())

    def test_nonfinite_train_and_eval_never_commit_a_partial_fit(self):
        from draftfit.training.strategies.base import DSparkTrainStrategy

        forward = DSparkTrainStrategy.forward_loss
        for fail_in in ("train", "eval"):

            def inject(self, batch, ctx=None):
                result = forward(self, batch, ctx)
                if batch.sample_ids[0].startswith(fail_in + ":"):
                    result.loss.detach().fill_(float("nan"))
                return result

            output = self.root / fail_in
            with (
                self.subTest(fail_in=fail_in),
                patch.object(DSparkTrainStrategy, "forward_loss", inject),
            ):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    train_batch(calls(), "tiny-cpu", output)
                self.assertFalse(output.exists())

    def test_legacy_module_entry_points_load_new_and_reused_batches(self):
        import subprocess
        import sys

        source = Path("examples/data/agent_traces/three-sessions.jsonl").resolve()
        first = self.root / "previous"
        current = self.root / "new"
        from draftfit.application.trace_batch import run

        def job(folder, previous=None):
            folder.mkdir()
            manifest = folder / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "sources": [{"kind": "transcript", "path": str(source)}],
                        "recipe": "tiny-cpu",
                        "previous": str(previous) if previous else None,
                    }
                )
            )
            return manifest

        run(job(first))
        receipt = json.loads((first / "result.json").read_text())
        subprocess.run(
            [
                sys.executable,
                "-m",
                "draftfit.agent_traces.batch",
                str(job(current, first / "result.json")),
            ],
            check=True,
            timeout=90,
        )
        reused = json.loads((current / "result.json").read_text())
        self.assertTrue(reused["unchanged"])
        self.assertEqual(reused["checkpoint_sha256"], receipt["checkpoint_sha256"])
        report = self.root / "legacy.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "draftfit.agent_traces.evaluation",
                "--batch",
                str(current),
                "--output",
                str(report),
                "--tokens",
                "5",
                "--trials",
                "1",
            ],
            check=True,
            timeout=90,
        )
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        measured = [row for row in rows if row["kind"] == "measurement"]
        self.assertEqual(
            {row["arm"] for row in measured}, {"target_only", "baseline", "adapted"}
        )
        self.assertTrue(all(row["parity"] for row in measured))
        # A prior implementation cannot satisfy the new cache key, but its
        # assignments must survive the rebuild even if the inputs are unchanged.
        receipt["fingerprint"] = "0" * 64
        (first / "result.json").write_text(json.dumps(receipt))
        rebuilt = self.root / "rebuilt"
        run(job(rebuilt, first / "result.json"))
        new = json.loads((rebuilt / "result.json").read_text())
        self.assertFalse(new.get("unchanged", False))
        self.assertEqual(new["training"]["split"], receipt["training"]["split"])
        self.assertEqual(new["checkpoint_sha256"], receipt["checkpoint_sha256"])
