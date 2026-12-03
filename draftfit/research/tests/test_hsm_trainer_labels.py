"""Observe real dense offline SDPA supervision; run with an optional local target."""

import argparse
import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from draftfit.algorithms.eagle3.data import (
    build_offline_collator,
    build_offline_normalizer,
)
from draftfit.algorithms.eagle3.model import OnlineEagle3Model
from draftfit.core.eagle3_adapters import SdpaLikeAdapter
from draftfit.modeling.draft.llama3_eagle import LlamaForCausalLMEagle3
from draftfit.modeling.target.target_head import TargetHead
from draftfit.offline_capture.transformers import OfflineTransformersCapture
from draftfit.research.papers.hidden_state_mixing.probe import (
    fixed_grid_states,
    observed_loss_mask,
)
from draftfit.runtime.contracts import TrainBatch
from draftfit.training.strategies.base import Eagle3TrainStrategy


def draft_for(config):
    return LlamaForCausalLMEagle3(
        LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            vocab_size=config.vocab_size,
            draft_vocab_size=config.vocab_size,
            target_hidden_size=config.hidden_size,
        )
    )


def capture_row(capture, ids):
    ids = ids[None]
    mask = torch.ones_like(ids)
    result = capture.capture(input_ids=ids, attention_mask=mask, loss_mask=mask)
    return build_offline_normalizer(ids.size(1))(
        dict(
            input_ids=ids[0],
            loss_mask=mask[0],
            hidden_state=result.last_hidden_states,
            aux_hidden_state=result.hidden_states,
        )
    )


@torch.no_grad()
def trace(target, config_dir):
    rows = [torch.arange(5, 13), torch.arange(17, 23)]
    capture = OfflineTransformersCapture(target)
    n = target.config.num_hidden_layers
    capture.set_capture_layers([0, n // 2, n - 1])
    batch = build_offline_collator()([capture_row(capture, row) for row in rows])
    docs = torch.where(batch["attention_mask"].bool(), torch.arange(2)[:, None], -1)
    head = TargetHead(config_dir)
    head.fc = target.get_output_embeddings()
    draft = draft_for(target.config)
    trainer = OnlineEagle3Model(draft, length=3)
    strategy = Eagle3TrainStrategy(trainer, target_head=head)
    views = []
    original = SdpaLikeAdapter.step_view

    def observe(adapter, **kwargs):
        state = original(adapter, **kwargs)
        views.append(state)
        return state

    with (
        patch.object(SdpaLikeAdapter, "step_view", observe),
        patch.object(draft, "compute_logits", wraps=draft.compute_logits) as readouts,
    ):
        result = strategy.forward_loss(
            TrainBatch(["A", "B"], "eagle3", batch, {"target_repr": "hidden_state"})
        )
    assert len(views) == 3 and torch.isfinite(result.loss)
    reference = [target(row[None], use_cache=False).logits[0] for row in rows]
    observed = observed_loss_mask(docs, batch["loss_mask"])
    teacher = draft.project_hidden_states(batch["hidden_state"])
    # Observe the actual mixed input at the backbone, not just the selection mask.
    with patch.object(draft, "backbone", wraps=draft.backbone) as calls:
        choices = [(docs >= 0) & ((batch["input_ids"] + r) % 2 == 0) for r in (0, 1)]
        states = list(
            fixed_grid_states(
                draft, batch["input_ids"], batch["hidden_state"], docs, choices
            )
        )
    ledger = []
    for depth, view in enumerate(views, 1):
        embeds, mixed = calls.call_args_list[depth - 1].args[:2]
        ttt_input = (
            teacher if depth == 1 else readouts.call_args_list[depth - 2].args[0]
        )
        torch.testing.assert_close(view.hidden_states, ttt_input, atol=0, rtol=0)
        for b, row in enumerate(rows):
            for c in range(docs.size(1)):
                j = c + depth - 1
                e = j + 1
                active = e < len(row)
                assert (
                    bool(view.position_mask[b, c])
                    == bool(view.loss_mask[b, c])
                    == active
                )
                if not active:
                    continue
                assert view.input_ids[b, c] == row[e]
                torch.testing.assert_close(
                    embeds[b, j], draft.embed_input_ids(row[e]), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    view.target_p[b, c],
                    reference[b][e].softmax(-1),
                    atol=1e-5,
                    rtol=1e-4,
                )
                assert view.target_token_ids[b, c] == reference[b][e].argmax()
                use_previous = depth > 1 and bool(choices[depth - 2][b, j])
                if use_previous:
                    # The prior TTT view at c, mapped to fixed-grid column j-1,
                    # supervised the token now consumed by this destination.
                    prior = views[depth - 2]
                    torch.testing.assert_close(
                        prior.target_p[b, c],
                        reference[b][j].softmax(-1),
                        atol=1e-5,
                        rtol=1e-4,
                    )
                    # A teacher at the unchanged trainer anchor c instead predicts
                    # x[c+1]. Unique token IDs expose this wrong source even
                    # if two teacher argmaxes happen to coincide.
                    assert row[c + 1] != row[e]
                    source_label = int(prior.input_ids[b, c + 1])
                    assert source_label == int(row[e])
                    source = states[depth - 2][b, j - 1]
                else:
                    source = teacher[b, j]
                    source_label = int(row[j + 1])
                torch.testing.assert_close(mixed[b, j], source, atol=0, rtol=0)
                next_id = int(row[e + 1]) if e + 1 < len(row) else None
                assert bool(observed[b, j]) == (next_id is not None)
                ledger.append(
                    dict(
                        doc=b,
                        step=depth,
                        anchor=c,
                        source_depth=depth - 1 if use_previous else 0,
                        source_grid=j - 1 if use_previous else j,
                        destination_grid=j,
                        source_anchor=c if use_previous else j,
                        source_predicts=source_label,
                        destination_input=int(view.input_ids[b, c]),
                        teacher_logit_index=e,
                        observed_next=next_id,
                        teacher_argmax=int(view.target_token_ids[b, c]),
                    )
                )
    return ledger


class TrainerLabelsTests(unittest.TestCase):
    def test_raw_tokens_and_teacher_distributions(self):
        with tempfile.TemporaryDirectory() as path, torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            config = LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=3,
            )
            config.save_pretrained(path)
            ledger = trace(LlamaForCausalLM(config).eval(), path)
        for depth, count in enumerate((10, 8, 6), 1):
            entries = [item for item in ledger if item["step"] == depth]
            self.assertEqual(
                sum(item["observed_next"] is not None for item in entries), count
            )
            self.assertEqual(sum(item["observed_next"] is None for item in entries), 2)

    def test_packed_label_grid_matches_separate_documents(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(29)
            draft = draft_for(
                LlamaConfig(vocab_size=32, hidden_size=16, num_attention_heads=2)
            )
            docs = torch.tensor([[2, 2, 2, 3, 3, 2, 2, 2, -1]])
            ids = torch.arange(5, 14)[None]
            aux = torch.randn(1, 9, 48)
            choices = [torch.ones_like(docs, dtype=torch.bool)] * 2
            packed = list(fixed_grid_states(draft, ids, aux, docs, choices))
            for lo, hi in [(0, 3), (3, 5), (5, 8)]:
                span = slice(lo, hi)
                separate = fixed_grid_states(
                    draft,
                    ids[:, span],
                    aux[:, span],
                    docs[:, span],
                    [choice[:, span] for choice in choices],
                )
                for got, want in zip(packed, separate, strict=True):
                    torch.testing.assert_close(got[:, span], want, atol=1e-5, rtol=1e-4)

    def test_observed_mask_at_internal_boundaries(self):
        docs = torch.tensor([[2, 2, 2, 3, 3, 2, 2, 2, -1]])
        mask = observed_loss_mask(docs, torch.ones_like(docs))
        self.assertEqual(mask.tolist(), [[1, 0, 0, 0, 0, 1, 0, 0, 0]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("local_target")
    args = parser.parse_args()
    torch.manual_seed(29)
    target = AutoModelForCausalLM.from_pretrained(
        args.local_target, local_files_only=True, dtype=torch.float32
    )
    print(json.dumps(trace(target.eval(), args.local_target), indent=2))
