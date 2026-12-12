"""Token-dependent DFlash feature routing (arXiv:2611.19085)."""

import torch
from torch.nn import functional as F


def route(taps, gate_weight):
    """Scale five ordered block outputs before feature projection.

    Returns the concatenated features in input precision and the FP32 gains.
    """
    if taps.ndim != 4 or taps.shape[-2] != 5 or taps.shape[-1] < 1:
        raise ValueError("expected [batch, tokens, 5, width] decoder outputs")
    if gate_weight.shape != taps.shape[-2:]:
        raise ValueError("expected gate weight [5, width]")
    if not taps.is_floating_point() or not gate_weight.is_floating_point():
        raise ValueError("expected floating taps and gate")
    with torch.autocast(device_type=taps.device.type, enabled=False):
        last = taps[:, :, -1]
        scale = torch.rsqrt(last.float().square().mean(-1, keepdim=True) + 1e-6)
        query = (last * scale.to(last.dtype)).float()
        gains = F.linear(query, gate_weight.float()).softmax(-1) * 5
        weighted = taps.float() * gains.unsqueeze(-1)
        return weighted.flatten(-2).to(taps.dtype), gains
