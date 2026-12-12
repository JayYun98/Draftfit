"""Shared MoFA routing on normalized attention inputs (arXiv:2611.21925)."""

import torch


def attention_inputs(layers, hidden_states):
    """Use the input to each decoder layer, before its attention projection."""
    if not layers or len(hidden_states) < len(layers):
        raise ValueError("expected a residual for each decoder layer")
    return torch.stack(
        [layer.input_layernorm(hidden_states[i]) for i, layer in enumerate(layers)],
        dim=2,
    )


def shared_context(features, router_logits, allowed, *, heads: int):
    """Return [batch, tokens, KV heads, width], reused by every draft layer."""
    if features.ndim != 4 or type(heads) is not int or heads < 1:
        raise ValueError("expected a 4D feature bank and positive KV head count")
    layers = features.shape[2]
    if router_logits.shape != (1, 1, layers) or allowed.shape != (layers,):
        raise ValueError("expected shared logits [1,1,layers] and a layer mask")
    if allowed.dtype != torch.bool or not allowed.any():
        raise ValueError("expected a nonempty boolean layer selection")
    if not features.is_floating_point() or not router_logits.is_floating_point():
        raise ValueError("expected floating features and logits")
    scores = router_logits[0, 0].float().masked_fill(~allowed, -torch.inf)
    weights = scores.softmax(0).to(features.dtype)
    mixed = torch.einsum("l,bsld->bsd", weights, features)
    return mixed.unsqueeze(2).expand(-1, -1, heads, -1)
