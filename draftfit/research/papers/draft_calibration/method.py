"""Full-vocabulary, single-position replay on two local causal language models."""

from statistics import mean

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from draftfit.research.reference_decode import distribution

GRID = (1.0, 0.8, 0.6, 0.4, 1.2)
DRAWS = 32768


def prefixes(paths, requests):
    tokenizers = [
        AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths
    ]
    vocab = tokenizers[0].get_vocab()
    if tokenizers[1].get_vocab() != vocab or set(vocab.values()) != set(
        range(len(vocab))
    ):
        raise ValueError("models must share a dense token-to-ID mapping")
    rows = [tok(requests, add_special_tokens=False)["input_ids"] for tok in tokenizers]
    if rows[0] != rows[1]:
        raise ValueError("tokenizers produced different request prefixes")
    ids = list(map(tuple, rows[0]))
    if len(set(ids)) != len(ids) or any(not row or len(row) > 128 for row in ids):
        raise ValueError(
            "use distinct tokenized requests of 1 to 128 tokens across both splits"
        )
    return ids, len(vocab)


@torch.inference_mode()
def logits(path, ids, vocab):
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    vectors = []
    for row in ids:
        z = model(torch.tensor([row]), use_cache=False).logits[0, -1].clone()
        if z.shape != (vocab,) or not torch.isfinite(z).all():
            raise ValueError("expected one finite logit per shared token")
        vectors.append(z)
    return vectors


def select(pairs):
    scores = {
        t: mean(torch.minimum(p, distribution(z, t)).sum().item() for p, z in pairs)
        for t in GRID
    }
    return max(scores, key=scores.get), scores


def draw(p, q, proposals, rng):
    """Verify the sampled IDs against the entire proposal law; repair only rejects."""
    u = torch.rand(len(proposals), generator=rng, dtype=torch.float64)
    accepted = u * q[proposals] < p[proposals]
    out = proposals.clone()
    rejects = int((~accepted).sum())
    if rejects:
        residual = (p - q).clamp_min(0)
        out[~accepted] = torch.multinomial(
            residual, rejects, replacement=True, generator=rng
        )
    return out, accepted


def marginal(p, sampled, verified):
    """Independently sum the accept mass and the common residual branch in NumPy."""
    p, sampled, verified = (v.numpy() for v in (p, sampled, verified))
    ratio = np.divide(p, verified, out=(p > 0).astype(p.dtype), where=verified > 0)
    kept = sampled * np.minimum(ratio, 1)
    residual = np.maximum(p - verified, 0)
    if residual.sum():
        return kept + (1 - kept.sum()) * residual / residual.sum()
    return kept


def audit(p, z, temp, seed):
    q, stale = distribution(z, temp), distribution(z, 1)
    rng = torch.Generator().manual_seed(seed)
    proposals = torch.multinomial(q, DRAWS, replacement=True, generator=rng)
    law = marginal(p, q, q)
    wrong = marginal(p, q, stale)
    target = p.numpy()
    event = wrong > target
    ids = np.arange(len(p))
    events = [event, ids == target.argmax(), *(ids % 8 == k for k in range(8))]
    out, accept = draw(p, q, proposals, rng)
    corrupted, _ = draw(p, stale, proposals, rng)
    expected = float(torch.minimum(p, q).sum())
    return {
        "temperature": temp,
        "expected_acceptance": expected,
        "sampled_acceptance": float(accept.double().mean()),
        "exact_output_tv": float(np.abs(law - target).sum() / 2),
        "sample_max_event_error": max(
            abs(float(mask[out.numpy()].mean() - target[mask].sum())) for mask in events
        ),
        "stale_q_event_excess": float(wrong[event].sum() - target[event].sum()),
        "sampled_stale_q_event_excess": float(
            event[corrupted.numpy()].mean() - target[event].sum()
        ),
    }


def replay(config):
    paths = (config.draft_path, config.target_path)
    requests = config.calibration_requests + config.evaluation_requests
    ids, vocab = prefixes(paths, requests)
    draft, target = (logits(path, ids, vocab) for path in paths)
    pairs = [(distribution(t, 1), z) for t, z in zip(target, draft)]
    split = len(config.calibration_requests)
    chosen, scores = select(pairs[:split])
    return {
        "scope": "one next token per fixed CPU prefix",
        "vocabulary": vocab,
        "draws_per_row_and_temperature": DRAWS,
        "calibration_mean_overlap": scores,
        "selected_temperature": chosen,
        "evaluation": [
            {
                "prefix_ids": ids[split + i],
                "seed": 261133111 + i,
                "arms": [
                    audit(p, z, t, 261133111 + i)
                    for t in dict.fromkeys((1.0, chosen, 0.6))
                ],
            }
            for i, (p, z) in enumerate(pairs[split:])
        ],
    }
