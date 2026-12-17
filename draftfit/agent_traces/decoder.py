"""Greedy target verification shared by live requests and replay measurements."""

import os
import sys
import time
from contextlib import ExitStack

import torch
from transformers import DynamicCache


def verifier_mode(device):
    return (
        "single_token_reference"
        if torch.device(device).type == "mps"
        else "parallel_block"
    )


def configure_reference(device):
    if torch.device(device).type == "mps":
        torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "interpreter": os.path.abspath(sys.executable),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }


def _propose(target, draft, anchor, taps, draft_cache, start, remaining):
    device = target.device
    size = draft.block_size
    block = anchor.new_full((1, size), draft.mask_token_id)
    block[:, :1] = anchor
    positions = torch.arange(draft_cache.get_seq_length(), start + size, device=device)[
        None
    ]
    hidden = draft(
        target_hidden=torch.cat([taps[i] for i in draft.target_layer_ids], dim=-1),
        noise_embedding=target.get_input_embeddings()(block),
        position_ids=positions,
        past_key_values=draft_cache,
        use_cache=True,
        is_causal=False,
    )
    draft_cache.crop(start)
    block[:, 1:] = draft._sample_draft_tokens(target, hidden, block)
    return block[:, : min(size, remaining + 1)]


def _verify_reference(target, cache, anchor, proposals, taps, tokens, budget, stops):
    """Advance the target cache only on committed entries, including a correction."""
    device = target.device
    committed = []
    accepted = 0
    while True:
        # Use exactly the target-only operation and advance only the
        # committed cache. A mismatch is the next round's anchor.
        next_token = (
            target(anchor, past_key_values=cache, use_cache=True)
            .logits.argmax(-1)[0, 0]
            .item()
        )
        if taps:
            committed.append(dict(taps))
        tokens.append(next_token)
        matched = accepted < len(proposals) and proposals[accepted] == next_token
        accepted += int(matched)
        if not matched or len(tokens) == budget or next_token in stops:
            break
        anchor = torch.tensor([[next_token]], device=device)
    if committed:
        taps.update(
            {i: torch.cat([step[i] for step in committed], dim=1) for i in taps}
        )
    return accepted


def _verify_parallel(target, cache, block, taps, tokens, budget, stops, start):
    posterior = (
        target(block, past_key_values=cache, use_cache=True)
        .logits.argmax(-1)[0]
        .tolist()
    )
    proposals = block[0, 1:].tolist()
    accepted = next(
        (i for i, t in enumerate(proposals) if t != posterior[i]),
        len(proposals),
    )
    if stops:
        accepted = next(
            (i + 1 for i, t in enumerate(proposals[:accepted]) if t in stops),
            accepted,
        )
    tokens.extend(proposals[:accepted])
    if len(tokens) < budget and tokens[-1] not in stops:
        tokens.append(posterior[accepted])
    cache.crop(start + accepted + 1)
    taps.update({i: x[:, : accepted + 1] for i, x in taps.items()})
    return accepted


@torch.inference_mode()
def decode(target, draft, ids, budget, *, stops=frozenset()):
    """Fixed token budget; the prefill predicts token one outside the decode timer."""
    device = target.device
    reference = verifier_mode(device) == "single_token_reference"
    prompt = torch.tensor([ids], device=device)
    cache = DynamicCache()
    taps = {}
    with ExitStack() as hooks:
        if draft is not None:
            draft_cache = DynamicCache()
            for i in draft.target_layer_ids:

                def capture(_module, _args, out, i=i):
                    taps[i] = out[0] if isinstance(out, tuple) else out

                hooks.callback(
                    target.model.layers[i].register_forward_hook(capture).remove
                )
        prefill = target(
            prompt, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        tokens = [prefill.logits[0, -1].argmax().item()]
        rounds = []
        started = time.perf_counter()
        while len(tokens) < budget and tokens[-1] not in stops:
            anchor = torch.tensor([[tokens[-1]]], device=device)
            start = len(ids) + len(tokens) - 1
            if draft is None:
                block = anchor
            else:
                block = _propose(
                    target,
                    draft,
                    anchor,
                    taps,
                    draft_cache,
                    start,
                    budget - len(tokens),
                )
            if draft is None or reference:
                accepted = _verify_reference(
                    target,
                    cache,
                    anchor,
                    block[0, 1:].tolist(),
                    taps,
                    tokens,
                    budget,
                    stops,
                )
            else:
                accepted = _verify_parallel(
                    target, cache, block, taps, tokens, budget, stops, start
                )
            if draft is not None:
                rounds.append(accepted)
        return tokens, rounds, time.perf_counter() - started
