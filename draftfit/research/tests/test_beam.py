"""Beam DFlash2 layout regressions. No target checkpoint is required."""

import unittest

import torch

from draftfit.modeling.draft.dflash2 import DFlash2DraftModel
from draftfit.research.papers.beam.method import (
    load_probe,
    probe_config,
    release_schema,
)

# Reflection/Beam-1.0-501B-A23B-DFlash2 config.json at 163b276 (Apache-2.0).
RELEASE = {
    "architectures": ["DFlash2BeamDraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "dflash_config": {
        "block_size": 16,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "final_logit_softcapping": 30,
        "mask_token_id": 151669,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [4, 16, 28, 40, 46],
    },
    "draft_vocab_size": 151936,
    "dtype": "bfloat16",
    "eos_token_id": 151674,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17408,
    "is_causal": False,
    "layer_types": [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
    ],
    "max_position_embeddings": 1048576,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 40,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 52,
    "pad_token_id": 151643,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_sliding_window": True,
    "vocab_size": 151936,
}


class BeamTests(unittest.TestCase):
    def test_release_and_tap_order(self):
        schema = release_schema(RELEASE)
        self.assertEqual(len(schema), 81)
        self.assertEqual(schema["fc.weight"], [5120, 25600])
        self.assertEqual(schema["candidate_selector.successor_codebook"], [151936, 256])
        nested = RELEASE["dflash_config"]
        changed = dict(nested, target_layer_ids=nested["target_layer_ids"][::-1])
        with self.assertRaisesRegex(ValueError, "163b276"):
            release_schema(dict(RELEASE, dflash_config=changed))

    def test_probe_reloads_without_changing_the_target_draw(self):
        original = DFlash2DraftModel(probe_config(RELEASE))
        state = original.state_dict()
        before = torch.random.get_rng_state()
        model = load_probe(RELEASE, state)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(model.training)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]), k)
        with self.assertRaisesRegex(ValueError, "FP32"):
            load_probe(RELEASE, {**state, "fc.weight": state["fc.weight"].half()})
        del state["fc.weight"]
        with self.assertRaisesRegex(RuntimeError, "fc.weight"):
            load_probe(RELEASE, state)
