"""Independent finite examples for opt-in training paper studies."""

import itertools
import json
import math
import unittest

import torch

from draftfit.research.papers.training_studies import (
    STUDIES,
    adaptation,
    blocks,
    control,
    memory,
    objectives,
)


def setUpModule():
    previous = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, previous)
    torch.set_num_threads(1)


class ObjectiveTests(unittest.TestCase):
    def test_full_windows_and_greedy_vs_sampling(self):
        q = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]])
        p = torch.tensor([[0.9, 0.1]]).expand_as(q)
        for greedy, expected in [
            (True, (0.2 + 0.14 + 0.7 + 0.35) / 2),
            (False, (0.3 + 0.24 + 0.8 + 0.48) / 2),
        ]:
            self.assertAlmostEqual(
                float(-objectives.acceptance_loss(q.log(), p, 2, greedy=greedy)),
                expected,
                6,
            )

    def test_power_limit_and_omitted_mass(self):
        z = torch.tensor([0.2, 0.3, 0.5]).log()
        p = torch.tensor([0.8, 0.2, 0.0])
        for beta, expected in [(0, 0.8 * math.log(4)), (0.5, 0.8), (1, 0.6)]:
            self.assertAlmostEqual(float(objectives.tvp(z, p, beta)), expected, 6)

    def test_soft_mtp_distills_hidden_but_head_keeps_hard_labels(self):
        ntp = torch.tensor([[1.0, 0.0]], requires_grad=True)
        future = torch.tensor([[0.0, 2.0]], requires_grad=True)
        head = torch.eye(2, requires_grad=True)
        loss = objectives.soft_mtp(ntp, future, head, torch.tensor([0]))
        hn, hf, wh = torch.autograd.grad(loss, (ntp, future, head))
        p, q = ntp.softmax(-1), future.softmax(-1)
        y = torch.tensor([[1.0, 0.0]])
        torch.testing.assert_close(hn, p - y)
        torch.testing.assert_close(hf, q - p)
        torch.testing.assert_close(wh, (p - y).T @ ntp + (q - y).T @ future)

    def test_mdraft_tempered_target_and_normalized_reach(self):
        p = torch.tensor([[[0.1, 0.9], [0.8, 0.2]], [[0.1, 0.9], [0.2, 0.8]]])
        y = torch.tensor([[0, 0], [1, 1]])
        # The half-power second-slot target is 2:1, not the arithmetic blend .65:.35.
        kl1 = -0.5 * math.log(4 * 0.1 * 0.9)
        kl2 = -0.5 * math.log(4 * 2 / 9)
        expected = ((kl1 + 0.2 * kl2) / 1.2 + (kl1 + kl2) / 2) / 2
        self.assertAlmostEqual(
            float(objectives.mdraft(torch.zeros(2, 2), p, y, 0.5)), expected, 6
        )

    def test_fredraft_expected_gradient_by_exact_enumeration(self):
        z = (
            torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=torch.double)
            .log()
            .requires_grad_()
        )
        q = z.softmax(-1)
        p = z.new_tensor([[0.2, 0.8], [0.1, 0.9], [0.8, 0.2]])
        # Sum the probability both proposals pass plus the probability just slot one passes.
        value = sum(
            torch.minimum(p[0, i], q[0, i]) * (1 + torch.minimum(p[i + 1], q[1]).sum())
            for i in range(2)
        )
        exact = torch.autograd.grad(-value, z)[0]
        for beta in (0, 0.3, 1):
            total = torch.zeros_like(z)
            for i, j in itertools.product(range(2), repeat=2):
                loss = objectives.fredraft(z, p[[0, i + 1]], torch.tensor([i, j]), beta)
                total += (q[0, i] * q[1, j]).detach() * torch.autograd.grad(loss, z)[0]
            torch.testing.assert_close(total, exact)

    def test_specopd_no_sibling_future_or_self_label(self):
        mask, rows = objectives.specopd_tree(4, [1, 2], 3)
        for branch, expected in enumerate(
            [
                [[0, 1], [0, 1, 4], [0, 1, 4, 5]],
                [[0, 1, 2], [0, 1, 2, 7], [0, 1, 2, 7, 8]],
            ]
        ):
            for i, row in enumerate(rows[branch]):
                self.assertEqual(mask[row].nonzero().flatten().tolist(), expected[i])
        # Missing teacher token has probability 1/3, not zero after renormalization.
        loss = objectives.specopd_loss(
            torch.zeros(2, 3, 2), torch.zeros(10, 3), rows, [0, 2]
        )
        self.assertAlmostEqual(float(loss), 1 - (2 / 3 + 4 / 9 + 8 / 27) / 3, 6)

    def test_cord_maximal_diagonal_and_marginals(self):
        s = torch.tensor([0.8, 0.2])
        t = s.flip(0)
        joint = objectives.cord_joint(s, t, 0.5)
        torch.testing.assert_close(joint, torch.tensor([[0.5, 0.3], [0.0, 0.2]]))
        torch.testing.assert_close(objectives.cord_joint(s, t, 0), s.diag())


class AdaptationTests(unittest.TestCase):
    def test_eda_prompt_outlier_excluded_and_private_router(self):
        ref = torch.tensor([[-1.0], [0.0], [1.0]])
        x = torch.tensor([[[100.0], [2.0], [4.0]]])
        mask = torch.tensor([[False, True, True]])
        self.assertAlmostEqual(
            float(adaptation.eda_scores(ref, x, mask, 1, 0.5)), 10.0, 5
        )
        actual = adaptation.eda_mix(x, x, 2 * x, torch.zeros(1, 2))
        torch.testing.assert_close(actual, 1.5 * x)

    def test_cotrain_isolation_and_attention_vs_dense(self):
        policy = torch.tensor(2.0, requires_grad=True)
        draft = torch.tensor(5.0, requires_grad=True)
        loss = adaptation.cotrain(policy.square(), [policy * 3], lambda h: h * draft)
        self.assertEqual(
            tuple(map(float, torch.autograd.grad(loss, (policy, draft)))), (4.0, 6.0)
        )
        scores = torch.tensor([1.0, 2.0, 5.0])
        v = torch.eye(3)
        partial = scores[:2].softmax(0) @ v[:2], scores[:2].logsumexp(0)
        result = adaptation.merge_attention(partial, (v[2], scores[2]))
        torch.testing.assert_close(result, scores.softmax(0))

    def test_t2d_open_mass_and_one_sided_constraint(self):
        u = (torch.arange(10000) + 0.5) / 10000
        z, p = adaptation.hard_concrete(torch.tensor(0.4), u)
        self.assertAlmostEqual(float((z > 0).float().mean()), float(p), 3)
        shape = adaptation.t2d_shape(
            torch.tensor([1.0, 0.0]), torch.tensor([0.5, 1.0]), torch.eye(2), 2
        )
        torch.testing.assert_close(shape, torch.tensor([1.0, 3.0, 1.0]))
        for ce, expected in [(0.0, 0.0), (1.0, 1.0), (4.0, 4.75)]:
            value, _, _ = adaptation.t2d_objective(
                torch.tensor(ce), 0.0, torch.tensor(0.0), 2.0, [1.0, 1.0], smoothing=1.0
            )
            self.assertEqual(float(value), expected)

    def test_fact_propagates_predicted_feature(self):
        f = torch.tensor([[[1.0], [90.0], [6.0]]])
        y = torch.tensor([[[2.0], [3.0]]])
        loss = adaptation.fact_loss(torch.add, f, y, lambda h: h, 2)
        # 1 + 2 -> 3 incurs SmoothL1 86.5; 3 + 3 -> 6 is exact.
        self.assertAlmostEqual(float(loss), 86.5 * 2 / 3, 5)

    def test_clustered_projection_and_full_vocab_tv(self):
        z = adaptation.clustered_logits(
            torch.tensor([[1.0]]),
            torch.tensor([[1.0], [9.0], [2.0], [3.0]]),
            torch.tensor([[0, 2], [1, 3]]),
            torch.tensor([[1.0], [-1.0]]),
            1,
        )
        self.assertEqual(z.argmax(-1).item(), 2)
        p = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
        loss = adaptation.gemma_mtp_loss(lambda h, y: (h, z), None, p, p)
        self.assertAlmostEqual(float(loss), 0.4)

    def test_dmtp_zero_init_gradients(self):
        x = torch.ones(4, 2)
        h = torch.ones(2, requires_grad=True)
        down = torch.ones(2, 1, requires_grad=True)
        up = torch.zeros(1, 2, requires_grad=True)
        y = adaptation.dmtp_block(x, h, down, up)
        torch.testing.assert_close(x, y)
        y.sum().backward()
        self.assertIsNone(h.grad)
        self.assertEqual(down.grad.norm().item(), 0)
        self.assertGreater(up.grad.norm().item(), 0)
        changed = adaptation.dmtp_block(x, h, down, torch.ones_like(up))
        self.assertEqual((changed != x).any(-1).tolist(), [False, True, False, False])


class BlockTests(unittest.TestCase):
    def test_jacobi_reads_previous_pass_not_fresh_token(self):
        # Base predicts zero. Positive predecessor code switches the prediction to one.
        z = blocks.wavefront(
            torch.ones(3, 1),
            1,
            torch.ones(1, 1),
            torch.tensor([[0.2, 0.0]]),
            torch.tensor([[0.0], [1.0]]),
            torch.tensor([[1.0], [0.0]]),
            torch.zeros(1, 3),
            torch.zeros(1, 1),
            torch.tensor([[0.0, 1.0]]),
            3,
        )
        self.assertEqual(
            z.argmax(-1).tolist(), [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
        )

    def test_lego_unlisted_predecessor_and_successor(self):
        z = torch.tensor([[1.0, 2.0], [5.0, 1.0], [0.0, 1.0]])
        ids, pairs = blocks.lego_tables(
            z,
            torch.ones(3, 1),
            torch.tensor([[2.0], [3.0]]),
            torch.tensor([[5.0], [7.0]]),
            1,
        )
        out = blocks.lego_logits(z, ids, pairs, torch.tensor([1, 1]))
        torch.testing.assert_close(
            out, torch.tensor([[1.0, 2.0], [20.0, 1.0], [0.0, 1.0]])
        )

    def test_arbora_duplicate_mass_and_late_match_not_rewarded(self):
        ids = torch.tensor([[[0, 1], [0, 1]], [[0, 2], [0, 2]]])
        tree = blocks.arbora_tree(ids, torch.zeros(2, 2, 2, 2), 6)
        self.assertEqual(tree[(0,)], 1.0)
        self.assertEqual(tree[(0, 0)], 0.5)
        z = torch.zeros(1, 2, 3, 2, requires_grad=True)
        paths = torch.tensor([[[1, 0, 0], [0, 1, 1]]])
        blocks.arbora_loss(z, paths, torch.zeros(1, 3, dtype=torch.long)).backward()
        self.assertEqual(float(z.grad[0, 0].norm()), 0.0)
        self.assertGreater(float(z.grad[0, 1].norm()), 0.0)

    def test_headstart_first_failure_mass_and_replacement_conditioning(self):
        q = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
        ids, mass, bonus = blocks.headstart(
            torch.zeros(2, 1),
            torch.zeros(3, 1),
            q.argmax(1),
            q,
            torch.eye(1),
            torch.eye(1),
            torch.zeros(6),
            1.0,
            2,
        )
        self.assertEqual(ids.tolist(), [[1, 2], [2, 0]])
        torch.testing.assert_close(mass, torch.tensor([[0.375, 0.125], [0.15, 0.1]]))
        self.assertEqual(float(bonus), 0.25)
        # Out-of-pool corrections still supervise the first rejection, not its suffix.
        self.assertAlmostEqual(
            float(blocks.headstart_loss(ids, mass, bonus, 0, 9)), math.log(2)
        )
        self.assertAlmostEqual(
            float(blocks.headstart_loss(ids, mass, bonus, 2, None)), math.log(4)
        )
        candidates = torch.arange(9)[None]
        uniform = torch.full((1, 9), 1 / 18)
        loss = blocks.headstart_loss(candidates, uniform, torch.tensor(0.5), 0, 2)
        self.assertAlmostEqual(float(loss), math.log(18) + math.log1p(math.exp(0.3)), 6)

    def test_linear_spec_scratch_delta_and_previous_token(self):
        state = torch.tensor([[4.0]])
        z, final = blocks.linear_spec(
            state,
            torch.zeros(2, 1),
            0,
            torch.tensor([[1.0], [2.0]]),
            torch.tensor([[1.0, 1.0, 2.0, 0.0, 0.0], [0.0] * 5]),
            torch.eye(1),
            torch.tensor([[0.0, 1.0]]),
            torch.zeros(1, 2),
        )
        # M1 = .25*4 + .5*2 = 2; M2 uses token 1, not the anchor again.
        self.assertEqual(float(final), 2.5)
        self.assertEqual(float(state), 4.0)
        self.assertEqual(z.argmax(-1).tolist(), [1, 1])


class MemoryTests(unittest.TestCase):
    def test_dfly2_replays_supplied_target_indices(self):
        replay = memory.exercise_dfly2((0, 11))
        self.assertEqual(replay["target_indices"], [0, 11])
        near_only = memory.exercise_dfly2(())
        self.assertEqual(near_only["shared_error"], near_only["near_only_error"])
        self.assertNotEqual(replay["shared_error"], near_only["shared_error"])

    def test_dfly2_union_and_block_inclusion(self):
        ident = torch.eye(1)
        read = memory.dfly2(
            torch.tensor([[3.0]]),
            torch.zeros(1, 1),
            torch.tensor([[1.0], [99.0], [2.0]]),
            torch.tensor([0, 2]),
            1,
            ident,
            ident,
            ident,
        )
        self.assertEqual(float(read), 2.0)

    def test_hidraft_page_mass_not_max_token_and_compact_positions(self):
        keys = (
            torch.tensor([4.0, 1.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0])
            .log()
            .reshape(1, 8, 1)
        )
        indices, pos = memory.hidraft(torch.ones(1, 1, 1), keys, 2, 2, 1)
        self.assertEqual(indices.tolist(), [2, 3, 6, 7])
        self.assertEqual(pos.tolist(), [0, 1, 2, 3])

    def test_speczip_integer_optimum_and_folded_read(self):
        ref = torch.tensor([[4.0, 2.0], [4.0, 0.0], [-2.0, 2.0], [-2.0, 0.0]])
        codec = memory.SpecZip.calibrate(ref, 2)
        self.assertEqual(codec.bits.tolist(), [2, 0])
        codes = codec.encode(ref)
        w = torch.tensor([[1.0], [3.0]])
        expected = codec.mean + codec.coordinates(codes) @ codec.basis[:, :1].T
        torch.testing.assert_close(codec.folded(codes, w), expected @ w)
        torch.testing.assert_close(expected[:, 1], torch.ones(4))
        torch.testing.assert_close(codec.serve(ref, w), ref[:, :1] + 3)

    def test_opq_saliency_and_non_greedy_budget(self):
        x = torch.tensor([[10.0, 1.0]])
        self.assertGreater(
            memory.opq_score(x, x + torch.tensor([[0.0, 1.0]])),
            memory.opq_score(x, x + torch.tensor([[1.0, 0.0]])),
        )
        choice = memory.opq_allocate(
            [[0, 0.9], [0, 0.6], [0, 0.6]], [[1, 3], [1, 2], [1, 2]], 5
        )
        self.assertEqual(choice, (0, 1, 1))
        with self.assertRaises(ValueError):
            memory.opq_allocate([[1.0]], [[2]], 1)


class ControlTests(unittest.TestCase):
    def test_workload_supply_limit_can_cancel_profitable_update(self):
        profile = dict(
            plain_rate=10,
            slope=1.0,
            intercept=0.0,
            acceptance=1.0,
            ceiling=2.0,
            training_tokens=100,
            training_rate=20,
            interference=0.2,
            elapsed=100,
            serving_spec=False,
            duties=[0.1, 0.5],
        )
        self.assertEqual(
            control.workload_control(**profile, supply=1), (False, 0.0, 0.0)
        )
        self.assertEqual(
            control.workload_control(**profile, supply=20), (False, 0.5, 710.0)
        )

    def test_rivet_preserves_gate_mass_and_excludes_rejected_suffix(self):
        p = torch.tensor([[0.1, 0.8, 0.1], [0.33, 0.34, 0.33]])
        y = control.rivet_route(p, 0.75, 0.2, 0.5, 0.95)
        torch.testing.assert_close(y[0], torch.tensor([0.0, 0.8, 0.0]))
        torch.testing.assert_close(y[1], p[1])
        f = torch.tensor([[[[0.1], [100.0], [100.0]], [[0.2], [0.0], [0.0]]]])
        bypass, _ = control.rivet_bypass(torch.ones_like(f), f, [(0, 2)], set(), 2)
        self.assertEqual(bypass, [0])

    def test_spirit_eliminates_close_inferior_ratio(self):
        samples = [(0.2, 7, 1, 1), (0.3, 1, 1, 1), (0.4, 5, 1, 2), (0.5, 9, 1, 1)]
        best, bracket, probe = control.spirit_zoom(
            samples, {r: 2 for r, *_ in samples}, 1.0, (0.1, 0.8)
        )
        self.assertEqual((best, bracket), (0.4, (0.2, 0.5)))
        self.assertAlmostEqual(probe, 0.3)


class ExerciseTests(unittest.TestCase):
    def test_repeatable_finite_results_no_global_rng_updates(self):
        before = torch.get_rng_state()
        for version, exercise in STUDIES.items():
            with self.subTest(version=version):
                result = exercise()
                self.assertTrue(result)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result, exercise())
                if "steps" in result:
                    self.assertGreaterEqual(result["steps"], 100)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
