"""Independent implementation of D-REAL, arXiv:2611.10432v1, Eqs. 8–10."""

import math
from typing import Callable

import torch
from torch import Tensor


def dreal_loss(
    draft_logits: Tensor,
    target_logits: Tensor,
    *,
    proposal_ids: Tensor,
    proposal_log_probs: Tensor,
    proposal_mask: Tensor | None = None,
    denominator_floor: float = 1e-8,
) -> Tensor:
    """Mean normalized loss over on-policy blocks with fixed proposal budget K.

    Both [B, K, V] logits must score the same draft prefixes. Supply [B, K]
    sampled IDs, their original log probabilities and an optional Boolean
    prefix mask. Each row includes at least one proposal. Set the floor to
    zero for Eq. 8 without the numerical safeguard from Section 3.3.
    """
    if draft_logits.ndim != 3 or not draft_logits.numel():
        raise ValueError("expected nonempty draft logits [B, K, V]")
    shape = draft_logits.shape[:2]
    if target_logits.shape != draft_logits.shape:
        raise ValueError("both models must score the same blocks and vocabulary")
    if proposal_ids.shape != shape or proposal_ids.dtype != torch.long:
        raise ValueError("proposal_ids must be long [B, K]")
    if proposal_log_probs.shape != shape:
        raise ValueError("proposal_log_probs must be [B, K]")
    scores = (draft_logits, target_logits, proposal_log_probs)
    if not all(t.is_floating_point() for t in scores):
        raise ValueError("logits and proposal log probabilities must be floating point")
    if not 0 <= denominator_floor <= 1:
        raise ValueError("denominator_floor must be in [0, 1]")

    active = proposal_mask
    if active is None:
        active = torch.ones_like(proposal_ids, dtype=torch.bool)
    if active.shape != shape or active.dtype != torch.bool:
        raise ValueError("proposal_mask must be Boolean [B, K]")
    if any(t.device != draft_logits.device for t in (*scores, proposal_ids, active)):
        raise ValueError("all tensors must share a device")
    if not active[:, 0].all() or (active[:, 1:] & ~active[:, :-1]).any():
        raise ValueError("each proposal mask must be a nonempty contiguous prefix")
    ids = proposal_ids.masked_fill(~active, 0)
    if ((ids < 0) | (ids >= draft_logits.size(-1))).any():
        raise ValueError("active proposal ID outside the vocabulary")

    use_double = any(t.dtype == torch.float64 for t in scores)
    dtype = torch.float64 if use_double else torch.float32
    log_b = proposal_log_probs.detach().to(dtype).masked_fill(~active, 0)
    if not torch.isfinite(log_b).all() or (log_b > 0).any():
        raise ValueError("expected finite nonpositive proposal log probabilities")
    padding = ~active.unsqueeze(-1)
    log_q = draft_logits.to(dtype).masked_fill(padding, 0).log_softmax(-1)
    log_p = target_logits.detach().to(dtype).masked_fill(padding, 0).log_softmax(-1)
    if not torch.isfinite(log_q).all() or not torch.isfinite(log_p).all():
        raise ValueError("active logits must yield finite log probabilities")
    index = ids.unsqueeze(-1)
    replay = log_q.detach().gather(-1, index).squeeze(-1)
    if not torch.allclose(replay[active], log_b[active], atol=1e-4, rtol=0):
        raise ValueError("sampled log probabilities do not match draft replay")

    log_mass = torch.minimum(log_q, log_p)
    overlap = log_mass.exp().sum(-1).masked_fill(~active, 0)
    if denominator_floor:
        log_b = log_b.clamp_min(math.log(denominator_floor))
    log_ratio = log_mass.gather(-1, index).squeeze(-1) - log_b
    log_survival = torch.cat(
        (log_ratio.new_zeros((shape[0], 1)), log_ratio[:, :-1].cumsum(1)), dim=1
    )
    return 1 - (overlap * log_survival.exp()).mean()


@torch.no_grad()
def sample_proposals(
    draft: Callable[[Tensor], Tensor],
    anchors: Tensor,
    *,
    horizon: int,
    generator: torch.Generator | None = None,
    eos_token_id: int | None = None,
) -> dict[str, Tensor]:
    """Record the unmodified draft path, including the first EOS."""
    if anchors.ndim != 2 or anchors.dtype != torch.long or not anchors.numel():
        raise ValueError("anchors must be nonempty long [B, L]")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    prefix = anchors
    log_probs = []
    for _ in range(horizon):
        logits = draft(prefix)[:, -1]
        if eos_token_id is not None and not 0 <= eos_token_id < logits.size(-1):
            raise ValueError("EOS outside the draft vocabulary")
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        log_q = logits.log_softmax(-1, dtype=dtype)
        token = torch.multinomial(log_q.exp(), 1, generator=generator)
        log_probs.append(log_q.gather(1, token))
        prefix = torch.cat((prefix, token), dim=1)
    ids = prefix[:, anchors.size(1) :]
    mask = torch.ones_like(ids, dtype=torch.bool)
    if eos_token_id is not None:
        mask[:, 1:] = ids[:, :-1].eq(eos_token_id).cumsum(1) == 0
    return dict(
        proposal_ids=ids,
        proposal_log_probs=torch.cat(log_probs, dim=1),
        proposal_mask=mask,
    )


def on_policy_loss(
    draft: Callable[[Tensor], Tensor],
    target: Callable[[Tensor], Tensor],
    anchors: Tensor,
    *,
    horizon: int,
    generator: torch.Generator | None = None,
    eos_token_id: int | None = None,
    denominator_floor: float = 1e-8,
) -> Tensor:
    """Sample and replay unpadded prefixes with deterministic causal scorers."""
    path = sample_proposals(
        draft, anchors, horizon=horizon, generator=generator, eos_token_id=eos_token_id
    )
    inputs = torch.cat((anchors, path["proposal_ids"][:, :-1]), dim=1)
    with torch.no_grad():
        target_logits = target(inputs)[:, -horizon:]

    return dreal_loss(
        draft(inputs)[:, -horizon:],
        target_logits,
        **path,
        denominator_floor=denominator_floor,
    )
