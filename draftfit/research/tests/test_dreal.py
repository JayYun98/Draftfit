"""CPU checks for the D-REAL estimator and its two-pass training path."""

import itertools
import unittest

import torch

from draftfit.research.papers.dreal import dreal_loss, on_policy_loss


def binary_rows(first):
    p = torch.tensor(first, dtype=torch.float64)
    return torch.stack((p, 1 - p), dim=-1)


class DRealTests(unittest.TestCase):
    def test_exact_tree_and_live_denominator_control(self):
        draft = binary_rows([0.7, 0.25, 0.6, 0.3, 0.8, 0.9, 0.2])
        logits = draft.log().requires_grad_()
        target = binary_rows([0.4, 0.6, 0.3, 0.5, 0.2, 0.45, 0.55])
        q = logits.softmax(-1)

        def count(node):
            if node >= len(q):
                return 0
            return sum(
                torch.minimum(q[node, token], target[node, token])
                * (1 + count(2 * node + 1 + token))
                for token in (0, 1)
            )

        exact = 1 - count(0) / 3
        expected = live = 0
        for path in itertools.product(range(2), repeat=3):
            nodes = [0, 1 + path[0], 3 + 2 * path[0] + path[1]]
            sampled_q = q[nodes, list(path)]
            probability = sampled_q.detach().prod()
            loss = dreal_loss(
                logits[nodes][None],
                target[nodes].log()[None],
                proposal_ids=torch.tensor([path]),
                proposal_log_probs=sampled_q.log()[None],
            )
            expected = expected + probability * loss

            mass = torch.minimum(q[nodes], target[nodes])
            ratio = mass[range(3), list(path)] / sampled_q
            survival = torch.stack((q.new_ones(()), ratio[0], ratio[0] * ratio[1]))
            live = live + probability * (1 - survival.dot(mass.sum(-1)) / 3)

        for estimate in (expected, live):
            torch.testing.assert_close(estimate, exact, atol=1e-12, rtol=0)
        reference, actual, wrong = [
            torch.autograd.grad(value, logits, retain_graph=True)[0]
            for value in (exact, expected, live)
        ]
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=0)
        self.assertGreater((wrong - reference).abs().max().item(), 1e-4)

    def test_fixed_budget_mask_and_frozen_inputs(self):
        draft = binary_rows([[0.7, 0.3], [0.4, float("nan")]]).log().requires_grad_()
        target = binary_rows([[0.4, 0.6], [0.5, 0.8]]).log().requires_grad_()
        behavior = 0.70003
        stored = (
            torch.tensor([[behavior, 0.7], [0.4, float("nan")]], dtype=torch.float64)
            .log()
            .requires_grad_()
        )
        loss = dreal_loss(
            draft,
            target,
            proposal_ids=torch.tensor([[0, 1], [0, -100]]),
            proposal_log_probs=stored,
            proposal_mask=torch.tensor([[True, True], [True, False]]),
        )
        self.assertAlmostEqual(loss.item(), 1 - (0.7 + 0.4 / behavior * 0.7 + 0.9) / 4)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertIsNone(stored.grad)
        self.assertTrue(torch.isfinite(draft.grad).all())
        self.assertEqual(draft.grad[1, 1].abs().sum().item(), 0)

    def test_floor_only_changes_rare_survival(self):
        draft = binary_rows([[1e-10, 0.25]]).log().requires_grad_()
        target = binary_rows([[0.5, 0.75]]).log()
        path = dict(
            proposal_ids=torch.tensor([[0, 0]]),
            proposal_log_probs=draft[:, :, 0].detach(),
        )
        safe = dreal_loss(draft, target, **path)
        exact = dreal_loss(draft, target, **path, denominator_floor=0)
        self.assertAlmostEqual((safe - exact).item(), 0.99 * 0.5 / 2)
        safe.backward()
        self.assertTrue(torch.isfinite(draft.grad).all())

    def test_rejects_stale_or_invalid_rollout(self):
        logits = torch.zeros(1, 3, 2)
        ids = torch.tensor([[1, 1, 0]])
        log_b = logits.log_softmax(-1)[:, :, 0]
        for overrides in (
            dict(proposal_ids=torch.tensor([[0, -100, 1]])),
            dict(proposal_log_probs=log_b - 0.1),
            dict(proposal_log_probs=log_b * float("nan")),
            dict(proposal_mask=torch.tensor([[True, False, True]])),
            dict(proposal_mask=torch.tensor([[False, False, False]])),
            dict(proposal_mask=torch.ones_like(ids)),
            dict(proposal_log_probs=log_b[:, :1]),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                path = dict(proposal_ids=ids, proposal_log_probs=log_b)
                dreal_loss(logits, logits, **(path | overrides))

    def test_replay_on_draft_branch_includes_eos_and_stops(self):
        draft = torch.nn.Embedding.from_pretrained(
            binary_rows([0.1, 0.4]).log(), freeze=False
        )
        teacher = torch.nn.Embedding.from_pretrained(
            binary_rows([0.7, 0.2]).log(), freeze=False
        )
        loss = on_policy_loss(
            draft,
            teacher,
            torch.tensor([[0, 1]]),
            horizon=3,
            eos_token_id=1,
            generator=torch.Generator().manual_seed(1),
        )
        self.assertAlmostEqual(loss.item(), 1 - (0.8 + 0.2 / 0.4 * 0.4) / 3)
        loss.backward()
        self.assertIsNone(teacher.weight.grad)
        self.assertTrue((draft.weight.grad.abs().sum(-1) > 0).all())
