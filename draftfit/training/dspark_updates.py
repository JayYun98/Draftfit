"""Screen MPS DSpark exports for impossible AdamW confidence updates."""

from __future__ import annotations

import torch
from safetensors import safe_open

HEAD_LR = 1e-4


def _confidence(directory):
    tensors = {}
    for path in directory.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                if name.startswith("confidence_head."):
                    tensors[name] = weights.get_tensor(name).float()
    return tensors


def check_head_update(folder, steps, learning_rate=HEAD_LR):
    """Compare only the small scalar predictor, including pre-fix batches."""
    if type(learning_rate) not in (int, float) or not 0 < learning_rate <= 1e-3:
        raise ValueError("Invalid DSpark learning rate.")
    before = _confidence(folder / "baseline")
    after = _confidence(folder / "checkpoint")
    if before.keys() != after.keys():
        raise ValueError(
            "Missing DSpark confidence weights. Check the batch or retrain."
        )
    for name, initial in before.items():
        # With AdamW defaults (.9, .999), Cauchy-Schwarz bounds the
        # bias-corrected first moment / RMS by
        # .1 / sqrt(.001 * (1 - .9**2 / .999)) < 8. Allow weight decay
        # and one BF16 rounding interval when the FP32 master is saved.
        bound = steps * learning_rate * (8 + 0.01 * initial.abs())
        tolerance = bound + (initial.abs() + bound) * torch.finfo(torch.bfloat16).eps
        if initial.shape != after[name].shape or not torch.all(
            (after[name] - initial).abs() <= tolerance
        ):
            raise ValueError(
                "Invalid DSpark confidence update. Use the baseline or retrain this batch."
            )
