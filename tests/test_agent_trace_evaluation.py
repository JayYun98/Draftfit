import hashlib
import unittest
from unittest.mock import patch

import torch

from draftfit.agent_traces.decoder import decode
from draftfit.agent_traces.evaluation import held_out
from draftfit.agent_traces.storage import encode
from draftfit.agent_traces.trainer import _tiny_models
from draftfit.modeling.draft.dspark import DSparkDraftModel


class ReplayTest(unittest.TestCase):
    def test_partition_and_snapshot(self):
        calls = [dict(session_id=s, trace_id="t", call_id="1") for s in ("a", "b")]
        split = dict(train=["a"], eval=["b"])
        h = hashlib.sha256(encode("tiny-cpu").encode())
        for c in calls:
            h.update(b"\n" + encode(c).encode())
        receipt = dict(
            training=dict(recipe="tiny-cpu", split=split), fingerprint=h.hexdigest()
        )
        raw = ("\n".join(map(encode, calls)) + "\n").encode()
        self.assertEqual(held_out(raw, receipt), calls[1:])
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            held_out(raw.replace(b'"1"', b'"2"'), receipt)
        receipt["training"]["recipe"] = "/unavailable/recipe.json"
        with self.assertRaisesRegex(ValueError, "missing snapshot"):
            held_out(raw, receipt)
        receipt["snapshot_sha256"] = hashlib.sha256(raw).hexdigest()
        self.assertEqual(held_out(raw, receipt), calls[1:])
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            held_out(raw.rstrip(), receipt)
        split["test"] = []
        with self.assertRaisesRegex(ValueError, "independent test"):
            held_out(raw, receipt)
        third = raw + (encode({**calls[1], "session_id": "c"}) + "\n").encode()
        receipt["snapshot_sha256"] = hashlib.sha256(third).hexdigest()
        split["test"] = ["c"]
        self.assertEqual([c["session_id"] for c in held_out(third, receipt)], ["c"])
        split["test"] = ["a", "c"]
        with self.assertRaisesRegex(ValueError, "partition"):
            held_out(third, receipt)
        split.pop("test")
        receipt["snapshot_sha256"] = hashlib.sha256(raw).hexdigest()
        split["train"].append("b")
        with self.assertRaisesRegex(ValueError, "partition"):
            held_out(raw, receipt)

    def test_partial_accept_rollback_and_budget(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            target, _, config = _tiny_models()
            draft = DSparkDraftModel(config).eval()
        ids = [20, 41, 28, 16]
        target.eval()
        with torch.inference_mode():
            expected = []
            for _ in range(9):
                logits = target(torch.tensor([ids + expected])).logits
                expected.append(logits[0, -1].argmax().item())
        self.assertEqual(decode(target, None, ids, 9)[0], expected)
        self.assertEqual(decode(target, draft, ids, 9)[0], expected)
        for model in (None, draft):
            for stop_at in (0, 2):
                eos = expected[stop_at]
                self.assertEqual(
                    decode(target, model, ids, 9, stops={eos})[0],
                    expected[: expected.index(eos) + 1],
                )
        # One correct proposal then a mismatch. Subsequent rounds must start
        # from the committed prefix, including the target's correction.
        proposals = torch.tensor(
            [
                [expected[1], (expected[2] + 1) % 257, 0],
                expected[3:6],
                expected[7:9] + [0],
            ]
        )
        with patch.object(
            draft, "_sample_draft_tokens", side_effect=proposals.split(1)
        ):
            output, rounds, _ = decode(target, draft, ids, 9)
        self.assertEqual(output, expected)
        self.assertEqual(rounds, [1, 3, 2])

    def test_reference_consumes_only_committed_tokens_and_taps(self):
        from contextlib import ExitStack

        from draftfit.agent_traces.decoder import verifier_mode

        self.assertEqual(verifier_mode("mps:0"), "single_token_reference")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            target, _, config = _tiny_models()
            draft = DSparkDraftModel(config).eval()
        target.eval()
        ids = [20, 41, 28, 16]
        layers = draft.target_layer_ids
        steps = {i: [] for i in layers}

        def record(i):
            def hook(module, args, out):
                steps[i].append(out[0] if isinstance(out, tuple) else out)

            return hook

        with ExitStack() as hooks:
            for i in layers:
                hooks.callback(
                    target.model.layers[i].register_forward_hook(record(i)).remove
                )
            greedy = decode(target, None, ids, 9)[0]

        proposals = [
            [greedy[1], (greedy[2] + 1) % 257, 0],
            greedy[3:6],
            greedy[7:9] + [0],
        ]
        # Prefill, two committed inputs (match + correction), then four
        # (three matches + bonus). Unverified proposals never enter the cache.
        for stop in (None, greedy[1], greedy[2], greedy[6]):
            contexts = []
            inputs = []
            with (
                patch(
                    "draftfit.agent_traces.decoder.verifier_mode",
                    return_value="single_token_reference",
                ),
                patch.object(
                    draft,
                    "_sample_draft_tokens",
                    side_effect=torch.tensor(proposals).split(1),
                ),
                draft.register_forward_pre_hook(
                    lambda m, a, kw: contexts.append(kw["target_hidden"]),
                    with_kwargs=True,
                ),
                target.register_forward_pre_hook(
                    lambda m, args: inputs.append(args[0].tolist()[0])
                ),
            ):
                result, rounds, _ = decode(
                    target, draft, ids, 9, stops=set() if stop is None else {stop}
                )
            expected = greedy if stop is None else greedy[: greedy.index(stop) + 1]
            self.assertEqual(result, expected)
            self.assertEqual(inputs, [ids, *([t] for t in expected[:-1])])
            if stop is None:
                self.assertEqual(rounds, [1, 3, 2])
            for context, (start, end) in zip(
                contexts, [(0, 1), (1, 3), (3, 7)], strict=False
            ):
                expected_hidden = torch.cat(
                    [torch.cat(steps[i][start:end], dim=1) for i in layers], dim=-1
                )
                self.assertTrue(torch.equal(context, expected_hidden))

    def test_weight_receipt_rejects_nonfinite_parameters(self):
        from draftfit.agent_traces.artifacts import model_digest

        model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            model.bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "nonfinite weight in bias"):
            model_digest(model)

    def test_mps_reference_requires_strict_deterministic_algorithms(self):
        from draftfit.agent_traces.decoder import configure_reference

        previous = torch.get_deterministic_debug_mode()
        try:
            torch.use_deterministic_algorithms(False)
            self.assertFalse(configure_reference("cpu")["deterministic_algorithms"])
            runtime = configure_reference("mps")
            self.assertTrue(runtime["deterministic_algorithms"])
            self.assertFalse(runtime["deterministic_warn_only"])
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.set_deterministic_debug_mode(previous)
