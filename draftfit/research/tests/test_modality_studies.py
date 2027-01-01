"""Counterexamples and control cases for the tiny paper exercises."""

import json
import math
import unittest

from draftfit.research.papers.modality_studies import (
    STUDIES,
    actions,
    agents,
    image,
    learning,
    sequence,
    vision,
    world,
)


class ExerciseContract(unittest.TestCase):
    def test_standalone_json_replay(self):
        for key, run in STUDIES.items():
            with self.subTest(key=key):
                first = run()
                self.assertIsInstance(first, dict)
                self.assertTrue(first)
                self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), run())

    def test_zero_initialization_control(self):
        for run in (
            learning.nextlat,
            learning.mmflash,
            learning.ra_rt,
            learning.draft_forcing,
            world.next_forcing,
            sequence.msmtp,
            vision.vistaspec,
        ):
            with self.subTest(run=run.__name__):
                trial = run()
                self.assertGreaterEqual(trial["steps"], 100)
                self.assertLess(trial["final"], trial["initial"])
                self.assertGreaterEqual(trial["final"], 0.0)

    def test_confident_wrong_logits_remain_finite(self):
        self.assertAlmostEqual(learning.mm_objective([60.0], [0], [1.0])[0], 60.0)
        loss, grad = learning.mtp_objective([60.0], [0.4])
        self.assertAlmostEqual(loss, 36 - learning.entropy([0.4, 0.6]))
        self.assertAlmostEqual(grad[0], 0.6)
        self.assertTrue(math.isfinite(learning.latent_objective([60.0], [-60.0])[0]))

    def test_frozen_projection_gradient(self):
        def loss(x):
            return learning.latent_objective([x], [1.7])

        diff = (loss(0.2 + 1e-5)[0] - loss(0.2 - 1e-5)[0]) / 2e-5
        self.assertAlmostEqual(loss(0.2)[1][0], diff)

    def test_mmflash_detaches_survival_and_bonus(self):
        loss, grads = learning.mm_objective([0.0, 0.0], [1, 1], [0.0, 1.0])
        self.assertAlmostEqual(loss, (0.75 + 0.75**2 * 1.5) * math.log(2))
        self.assertEqual(grads, [-0.375, -(0.75**2) * 0.75])
        self.assertEqual(
            learning.visual_scores([[0.5, 0.5]], [[0.5, 0.5]], [0.1]), [0.0]
        )

    def test_horizon_weight_and_cdf_direction(self):
        _, g = learning.mtp_objective([0.0] * 4, [1.0] * 4)
        self.assertAlmostEqual(g[3] / g[0], 0.7**3)
        self.assertEqual(
            learning.verifier_labels([[1], [3]], [[1], [1]], [0.1, 0.9]), [1.0, 0.0]
        )


class VisualContext(unittest.TestCase):
    def test_compression_preserves_absolute_text_offsets(self):
        result = vision.compress([[0], [2], [9]], [0, 2], 2)
        self.assertEqual(result, {"centers": [[1], [9]], "text_positions": [3, 4]})
        with self.assertRaises(ValueError):
            vision.compress([[1], [2]], [0, 0], 1)

    def test_long_patch_grid(self):
        out = vision.prune([[1 / 1024] * 1024], [0] * 6, [0.1, 0.1], [1, 2])
        self.assertEqual(out["kept"], [0, 1])
        self.assertTrue(all(math.isfinite(x) for x in out["scores"]))

    def test_ascending_motion_uses_smaller_budget(self):
        def keep(z):
            return vision.prune(
                [[0.1, 0.7, 0.2]], [0, 0, z, 0, 0, 0], [0.1, 0.1], [1, 2]
            )["kept"]

        self.assertEqual(keep(-0.01), [1, 2])
        self.assertEqual(keep(0.01), [1])

    def test_lease_includes_mandatory_mass(self):
        source = [([1], [1])] * 3
        current = [([1], [4]), ([2], [1]), ([1], [1])]
        result = vision.token_lease(source, current, [0, 0, 3], [0], 0.11)
        self.assertEqual(result["reuse"], [1])
        self.assertFalse(vision.token_lease(source, current, [0, 0, 3], [], 0)["reuse"])
        with self.assertRaises(ValueError):
            vision.token_lease(source, current, [0], [], 0.5)

    def test_votes_outrank_outlier_and_break_ties_by_score(self):
        keys = [[[1], [0]], [[2], [0]], [[0], [50]]]
        self.assertEqual(vision.evidence([[1]] * 3, keys, 1, 1), [0])
        self.assertEqual(vision.evidence([[1]] * 2, keys[1:], 1, 1), [1])
        self.assertEqual(vision.routed_heads(1, [2, 3], 5, [3, 4], 1), [[1], [0]])

    def test_observed_branches_and_request_reset(self):
        memory = vision.PredictionMemory()
        memory.observe([("aa", {"x": 1}), ("ba", {"y": 1})])
        self.assertEqual(memory.lookup("ba", 1), {"y": 1})
        memory.reset_request()
        self.assertEqual(memory.lookup("ba", 1), {"x": 1})
        memory.observe([("a", {"z": 1})])
        self.assertEqual(memory.lookup("ba", 1), {"z": 1})

    def test_joint_error_can_hide_both_risks(self):
        risks = vision.joint_risks([1, 0], [0, 1], [0.5, 0.5], [0.5, 0.5])
        self.assertEqual(risks, {"joint": 0, "text": 1, "response": 1})

    def test_recue_changes_ranking_with_current_image(self):
        def best(x):
            return vision.rerank([x], [1], [2], {"a": [1], "b": [-1]}, [])["ranking"][0]

        self.assertEqual((best(2), best(-2)), ("a", "b"))
        self.assertEqual(vision.compact(1, [3, 2], 1)["gather"], [0, 4, 5])


class SequenceDecisions(unittest.TestCase):
    def test_merge_checks_positions_even_when_all_labels_agree(self):
        def predict(x):
            return [(1, 0.9), (1, 0.7), (1, 0.8 if x[0] else 0.6)]

        out = sequence.unmask_round([None] * 3, predict, 3)
        self.assertEqual(out["state"], [1, None, None])
        self.assertEqual(
            sequence.unmask_round(out["state"], predict, 3)["state"], [1, 1, 1]
        )

    def test_temporal_alignment_and_pool_priority(self):
        words = [(1, 2), (2, 3), (5, 2), (6, 4)]
        self.assertEqual(sequence.transcript_draft(words, 5, [2]), [4])
        self.assertEqual(
            sequence.pool_draft([1, 2], [[1, 2, 3, 0, 4], [2, 5]], 0), [3, 0]
        )
        self.assertEqual(
            sequence.speaker_links(
                [(1, 3, "b"), (3, 6, "a")], [(1, 5, "x"), (5, 6, "y")]
            ),
            {"b": "x", "a": "y"},
        )

    def test_local_frame_cache_and_mask_boundaries(self):
        frames = sequence.codec_frames(
            2, lambda prior: (0, len(prior)), lambda _, frame: len(frame), 3
        )
        self.assertEqual(frames, [[0, 1, 2], [1, 1, 2]])
        self.assertEqual(
            sequence.speech_spans([1, 2, 3, 4], [1], 2)["labels"], [[2, 3, 4]]
        )
        with self.assertRaises(ValueError):
            sequence.speech_spans([1, 2, 3, 4], [2], 2)

    def test_ctc_merge_before_blank_removal_and_quote_stop(self):
        values = sequence.schema_values(
            {"a": ["y_", 'xx_x"_', "z"], "b": ["b_", "bc_", 'bcd"']}
        )
        self.assertEqual(values, {"a": ["x", "x", '"'], "b": ["b", "c", "d", '"']})
        self.assertEqual(
            sequence.ptp_visibility([0, 1, 1, 1], 3, 2, 1), [[2, 3], [2, 3, 4]]
        )

    def test_stale_jacobi_suffix_must_be_regenerated(self):
        result = sequence.settle_box([0] * 4, lambda x: sum(x) + 1, passes=1)
        self.assertEqual(result["fallback"], 3)
        self.assertEqual(result["coordinates"], [1, 2, 4, 8])

    def test_frontier_can_hide_winner(self):
        def query(prefix):
            return {
                "": {"a": 0.6, "b": 0.4},
                "a": {"0": 0.5, "1": 0.5},
                "b": {"0": 0.9, "1": 0.1},
            }[prefix]

        def search(extra):
            return sequence.certify(["a0", "a1", "b0", "b1"], ["a0"], query, 1, extra)

        self.assertFalse(search(0)["certified"])
        self.assertEqual(search(1)["top"], ["b0"])
        self.assertTrue(search(1)["certified"])
        self.assertTrue(
            sequence.certify(["a0"], ["a0"], lambda _: self.fail(), 1, 0)["certified"]
        )


class ActionDecisions(unittest.TestCase):
    def test_retrieval_disagreement_requires_verifier(self):
        zero = [0.0] * 7
        a = [1.0] + zero[1:]

        def route(rows):
            return actions.retrieval_gate([zero] * 3, rows, [1.0, 1.0])["via"]

        self.assertEqual(route([a, zero]), "verify")
        self.assertEqual(route([a, a]), "consensus")
        self.assertEqual(route([zero, a]), "kinematic")
        self.assertEqual(actions.error_moment([a[:6]] * 2, [zero[:6]] * 2)[0][0], 1.0)

    def test_grip_mismatch_and_wrapped_heading(self):
        ref = [[0] * 6 + [1]] * 3
        draft = [ref[0], [0] * 6 + [-1], ref[0]]
        self.assertEqual(actions.robot_prefix(draft, ref, [0.1] * 6), 1)
        self.assertEqual(
            actions.trajectory_prefix(
                [[0.3, 0.5, 3.14], [0.31, 0, 0]], [[0, 0, -3.14]] * 2, heading=0.01
            ),
            1,
        )

    def test_correct_first_failed_euler_step(self):
        result = actions.sag_window([0], [1], [0.1, 0.5, 0.1], lambda i, x: [2], 0.2)
        self.assertEqual(result["accepted"], 1)
        self.assertAlmostEqual(result["state"][0], 1.1)
        self.assertEqual(
            world.weighted_reuse([1, 2, 1], [[[0], [1]]] * 3, 1)["accepted"], 1
        )

    def test_feedback_shift_and_gripper_exclusion(self):
        def updated(offset):
            return actions.feedback(
                [0.0, 1.0], offset, [0.0], 0.5, lambda x, t: [-1.0], 0.01
            )

        self.assertTrue(updated(0)["replan"])
        self.assertFalse(updated(1)["replan"])
        result = actions.check_redraw(
            [[1.0, 0.0]], [[1.0, 10.0]], [0.1, 0.9], lambda z, s: [[0.0, 0.0]], 0.01, 1
        )
        self.assertFalse(result["redraw"])
        self.assertEqual(result["action"], [[1.0, 1.0]])


class WorldAndAgentDecisions(unittest.TestCase):
    def test_reflection_keeps_orthogonal_noise(self):
        result = world.couple([2, 0], [0, 0], [1, 2], 1, 0.5)
        self.assertEqual(result["sample"], [-1, 2])
        self.assertTrue(world.couple([2], [2], [1], 1, 1)["accepted"])

    def test_padded_targets_and_boundary_deferral(self):
        future = world.chunk_targets([2, 3], 1, 0.5, 3, [1, 2])
        self.assertEqual(future["valid"], [True, False])
        self.assertEqual(future["noisy"][0], 1.5)
        self.assertEqual(
            world.splice([1, 2], 1, [1, 2, 3], {0: 1, 1: 3}, lambda _: self.fail())[
                "latents"
            ],
            [1, 2],
        )
        self.assertEqual(
            world.splice([1, 2], 1, [1, 2, 3], {0: 1, 1: 2}, lambda x: [3])["latents"],
            [1, 3],
        )

    def test_refine_reuses_probe_and_reject_runs_sampler(self):
        def call(x, sampler):
            return world.probe([x], [1.5], [1], 0.5, [0.1, 0.5], sampler)

        self.assertEqual(call(0.7, self.fail)["output"], [1])
        self.assertEqual(call(0.95, self.fail)["output"], [0.95])
        self.assertEqual(call(0.1, lambda: [3])["output"], [3])

    def test_sibling_exclusion_in_split_attention(self):
        result = world.branch_attention(
            [(1000, 2)], {"a": [(1000, 0)], "b": [(2000, 7)]}
        )
        self.assertEqual(result, {"a": 1, "b": 7})

    def test_fallback_after_dedup_and_budget_shift(self):
        calls = []

        def score(x):
            calls.append(x)
            return 0.4

        self.assertEqual(
            agents.cascade(["a", "a"], score, 0.5, lambda: "b")["action"], "b"
        )
        self.assertEqual(calls, ["a"])
        self.assertEqual(
            agents.allocate([0.9, 0.1], [(9, 10), (8, 10)], 2, 2, 0.5)["draft"], 1
        )
        self.assertAlmostEqual(agents.control(0.5, [1, 0], [0, 1], False, beta=0), 0.1)
        self.assertAlmostEqual(agents.control(0.5, [1, 0], [1, 0], True), 0.6)


class ImageDecisions(unittest.TestCase):
    def test_budget_and_prefix_priority(self):
        self.assertEqual(image.prefix_tree([[0.8, 0.2], [0.9, 0.1]], 2), [[0], [0, 0]])
        self.assertEqual(
            image.topology([[0.8, 0.2], [0.6, 0.4]], 3, 2), [[1, 1, 2], [0, 1, 1]]
        )
        self.assertEqual(image.janus_window("multi_object_counting", 159), 32)
        self.assertEqual(image.janus_window("multi_object_counting", 160), 16)

    def test_ordering_includes_sliding_windows(self):
        matrix = [[0] * 4 for _ in range(4)]
        matrix[1][2] = 0.8
        self.assertAlmostEqual(image.ordering_cost(matrix, [0, 1, 2, 3], 3), 0.2)
        self.assertEqual(image.ordering_cost(matrix, [0, 2, 1, 3], 3), 0.0)

    def test_mass_alone_cannot_override_geometry(self):
        codes = [[1, 0], [1, 0.1], [-1, 0]]

        def allow(token, minimum):
            return image.quality_gate(
                token, [0.5, 0.3, 0.2], codes, 3, minimum, 0, 0.5, 0.1
            )

        self.assertTrue(allow(0, 1))
        self.assertTrue(allow(1, 0.75))
        self.assertFalse(allow(1, 0.9))
        self.assertFalse(allow(2, 0.1))

    def test_rrsd_first_failure_vs_stale_failure(self):
        codes = [[1, 0], [1, 0.1], [-1, 0]]

        def replay(first):
            return image.replace_rejected(
                [0, 2], {0, 1}, {0: first, 1: [0]}, {0: 2}, codes, 0.95
            )

        self.assertEqual(replay([2])["committed"], [2])
        hit = replay([2, 1, 0])
        self.assertEqual(hit, {"committed": [1], "recompute_from": 0, "deferred": [2]})
