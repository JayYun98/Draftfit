"""Opt-in CPU checks for Reflection's Beam-1.0-501B-A23B-DFlash2."""

import hashlib
import json

import torch

from draftfit.modeling.draft.dflash2 import DFlash2Config, DFlash2DraftModel

# SHA-256 of the canonical config at Reflection revision 163b276. Includes
# order-sensitive taps, attention window, positional encoding and soft cap.
_CONFIG = "fa3c5002a78bb9b915ccba6e6ad0f35cdc766236e47035e1231ae29ff6adfc37"


def _check_release(raw: dict) -> None:
    data = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(data.encode()).hexdigest() != _CONFIG:
        raise ValueError("expected the Beam DFlash2 config at 163b276")


def release_schema(raw: dict) -> dict[str, list[int]]:
    """Inspect the exact released configuration without allocating the draft."""
    _check_release(raw)
    with torch.device("meta"):
        model = DFlash2DraftModel(DFlash2Config(**raw))
    return {k: list(v.shape) for k, v in model.state_dict().items()}


def probe_config(raw: dict) -> DFlash2Config:
    """Derive the reduced fixture, retaining window, taps, depth and soft cap."""
    _check_release(raw)
    cfg = DFlash2Config(
        **dict(
            raw,
            hidden_size=16,
            intermediate_size=32,
            head_dim=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
            draft_vocab_size=32,
            pad_token_id=0,
            eos_token_id=30,
            dflash_config=dict(
                raw["dflash_config"],
                mask_token_id=31,
                block_size=4,
                conv_group_size=8,
                selector_top_k=3,
                selector_rank=4,
            ),
        )
    )
    cfg._attn_implementation = "eager"
    return cfg


def load_probe(raw: dict, state: dict[str, torch.Tensor]) -> DFlash2DraftModel:
    """Load the small FP32 probe strictly, without changing the registry."""
    cfg = probe_config(raw)
    if any(t.dtype != torch.float32 or t.device.type != "cpu" for t in state.values()):
        raise ValueError("expected FP32 CPU tensors")
    # Rebuilding the probe must not change the next random target fixture.
    with torch.random.fork_rng(devices=[]):
        model = DFlash2DraftModel(cfg).float()
    model.load_state_dict(state, strict=True)
    return model.eval()
