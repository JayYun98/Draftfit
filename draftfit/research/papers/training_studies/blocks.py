"""Single-block proposal and outcome scoring primitives."""

import math

import torch
from torch.nn import functional as F

from ._tiny import fit


def wavefront(
    hidden, anchor, down, base_head, codes, mix, qkv, mlp, correction, passes=5
):
    """Strictly causal one-head Jacobi refinement. Return [passes+1,T,V] logits."""
    projected = hidden @ down
    base = projected @ base_head
    history = [base]
    z = F.rms_norm(projected, (projected.size(-1),))
    mask = torch.ones(len(hidden), len(hidden), dtype=torch.bool).tril(-1)
    for _ in range(passes):
        previous = history[-1].argmax(-1)
        ids = torch.cat([previous.new_tensor([anchor]), previous[:-1]])
        u = F.silu(torch.cat([codes[ids], z], -1) @ mix)
        norm = (u.size(-1),)
        q, k, v = (F.rms_norm(u, norm) @ qkv).chunk(3, -1)
        scores = (q @ k.T / math.sqrt(q.size(-1))).masked_fill(~mask, -torch.inf)
        # Slot zero has no legal key and receives no attention update.
        u = u + F.pad(scores[1:].softmax(-1) @ v, (0, 0, 1, 0))
        u = u + F.silu(F.rms_norm(u, norm) @ mlp)
        history.append(base + F.rms_norm(u, norm) @ correction)
    return torch.stack(history)


def exercise_wavefront():
    g = torch.Generator().manual_seed(145)
    args = [
        torch.randn(a, b, generator=g)
        for a, b in [(8, 6), (6, 3), (3, 9), (9, 4), (7, 4), (4, 12), (4, 4), (4, 9)]
    ]
    z = wavefront(args[0], 2, *args[1:], passes=9)
    tokens = z.argmax(-1)
    return {
        "changed_per_pass": (tokens[1:] != tokens[:-1]).sum(-1).tolist(),
        "fixed_point": bool(torch.equal(tokens[-2], tokens[-1])),
    }


def lego_tables(base, projected, predecessor, successor, k):
    """DFlux: precompute [T-1,k,k] residuals for adjacent candidate pairs."""
    ids = base.topk(k).indices
    pairs = (predecessor[ids[:-1]] * projected[1:, None]) @ successor[
        ids[1:]
    ].transpose(-1, -2)
    return ids, pairs


def lego_logits(base, ids, pairs, previous):
    """Previous tokens for slots 1..T-1; leave slot 0 and unsupported pairs unchanged."""
    match = ids[:-1] == previous[:, None]
    delta = (match[..., None] * pairs).sum(1)
    return torch.cat([base[:1], base[1:].scatter_add(1, ids[1:], delta)])


def exercise_lego():
    g = torch.Generator().manual_seed(2)
    base = torch.randn(6, 9, generator=g)
    codes = torch.randn(2, 9, 3, generator=g)
    ids, pairs = lego_tables(base, torch.randn(6, 3, generator=g), *codes, 3)
    z = lego_logits(base, ids, pairs, ids[:-1, 1])
    fallback = lego_logits(base, ids, pairs, base[:-1].argmin(-1))
    return {
        "changed_logits": int((base != z).sum()),
        "fallback_max_error": float((fallback - base).abs().max()),
    }


def arbora_tree(candidates, pair_scores, budget):
    """Exact tiny-tree ranking. IDs [E,T,K], logits [E,T,K,K]; parent 0 at root."""
    if budget < 1:
        raise ValueError("need positive node budget")
    mass = {}
    probs = pair_scores.softmax(-1)
    for ids, expert in zip(candidates.tolist(), probs.tolist(), strict=True):
        frontier = [((), 0, 1.0)]
        for tokens, table in zip(ids, expert, strict=True):
            frontier = [
                (path + (tok,), j, p * table[parent][j])
                for path, parent, p in frontier
                for j, tok in enumerate(tokens)
            ]
            for path, _, score in frontier:
                mass[path] = mass.get(path, 0.0) + score
    return dict(sorted(mass.items(), key=lambda x: (-x[1], len(x[0]), x[0]))[:budget])


def arbora_loss(logits, paths, labels, gamma=7.0):
    """[batch,expert,position,vocab]; use accepted prefix, not total matches."""
    accepted = (paths == labels[:, None]).cumprod(-1).sum(-1)
    winner = accepted.argmax(1)
    z = logits[torch.arange(len(labels)), winner]
    ce = F.cross_entropy(z.transpose(1, 2), labels, reduction="none")
    return (ce.mean(0) * torch.softmax(-torch.arange(z.size(1)) / gamma, 0)).sum()


def exercise_arbora():
    g = torch.Generator().manual_seed(315)
    x = torch.randn(40, 3, 4, generator=g)
    labels = (x @ torch.randn(4, 6, generator=g)).argmax(-1)
    initial = torch.randn(2, 4, 6, generator=g)

    def logits(w):
        return torch.einsum("btd,edv->betv", x, w)

    def arm(mcl):
        def step(t, w):
            z = logits(w)[:32]
            if mcl:
                return arbora_loss(z, z.argmax(-1), labels[:32])
            return F.cross_entropy(
                z.flatten(0, 2), labels[:32, None].expand(-1, 2, -1).flatten()
            )

        def score(w):
            matches = logits(w)[32:].argmax(-1) == labels[32:, None]
            return matches.cumprod(-1).sum(-1).max(1).values.float().mean()

        return fit([initial], step, score)

    candidates = logits(initial)[0].topk(2).indices
    tree = arbora_tree(candidates, torch.randn(2, 3, 2, 2, generator=g), 6)
    return {
        "steps": 120,
        "winner_oracle_prefix": arm(True),
        "all_oracle_prefix": arm(False),
        "prefixes": [list(path) for path in tree],
    }


def headstart(states, embeddings, draft, q, down, up, accept, alpha, k):
    """Pre-token [T,D] states, [V,D] embeddings. Return alternative IDs, joint masses and full acceptance probability."""
    if not 1 <= k < q.size(1):
        raise ValueError("need k non-draft alternatives")
    scores = states @ down @ up @ embeddings.T / math.sqrt(states.size(-1))
    ids = q.scatter(1, draft[:, None], -1.0).topk(k).indices
    other = scores.gather(1, ids)
    margin = scores.gather(1, draft[:, None]) - other.amax(-1, keepdim=True)
    logp = q.gather(1, draft[:, None]).log().clamp_min(-20) / 5
    entropy = -torch.special.xlogy(q, q).sum(-1, keepdim=True) / 5
    top = q.topk(2).values
    features = torch.cat(
        [
            torch.ones_like(margin),
            margin,
            logp,
            entropy,
            top[:, :1] - top[:, 1:],
            states,
        ],
        1,
    )
    a = (features @ accept).sigmoid()
    correction = (other + alpha * q.gather(1, ids).log()).softmax(1)
    prefix = torch.cat([a.new_ones(1), a.cumprod(0)[:-1]])
    return ids, (prefix * (1 - a))[:, None] * correction, a.prod()


def headstart_loss(ids, mass, bonus, boundary, correction, eta=1.0, zeta=1.0):
    """Single cycle. boundary == T means full acceptance. Use summed BCE per cycle."""
    if not 0 <= boundary <= len(ids):
        raise ValueError("invalid rejection boundary")
    if boundary == len(ids):
        return -bonus.log()
    reject = mass[boundary].sum()
    bce = -reject.log()
    hit = ids[boundary] == correction
    if not hit.any():
        return bce
    truth = mass[boundary, hit].sum()
    mask = torch.zeros_like(mass, dtype=torch.bool)
    mask[boundary] = hit
    competing = mass[~mask]
    if competing.numel() < 8:
        raise ValueError("ranking needs at least eight competitors")
    eighth = competing.topk(8).values[-1]
    return (
        bce
        - eta * (truth / reject).log()
        + zeta * F.softplus(0.3 + eighth.log() - truth.log())
    )


def exercise_headstart():
    g = torch.Generator().manual_seed(74)
    h = torch.randn(6, 4, generator=g)
    e = torch.randn(10, 4, generator=g)
    q = (h @ e.T).softmax(-1)
    down = torch.randn(4, 2, generator=g)
    up = torch.randn(2, 4, generator=g)

    def probe(a, scale):
        return headstart(h, e, q.argmax(-1), q, down, up, a, scale, 8)

    initial = [torch.zeros(9), torch.tensor(0.5)]
    ids, _, _ = probe(*initial)
    boundary = 3
    correction = int(ids[boundary, 1])

    def loss(t, a, scale):
        return headstart_loss(*probe(a, scale), boundary, correction)

    def metric(a, scale):
        _, mass, _ = probe(a, scale)
        return mass[boundary, 1]

    return {
        "steps": 120,
        "initial_pair_mass": float(metric(*initial)),
        "fitted_pair_mass": fit(initial, loss, metric),
    }


def linear_spec(memory, hidden, anchor, embeddings, projection, output, bias, lm):
    """Single GDN head. projection maps [previous embedding; h] to q,k,v,beta,alpha."""
    token = anchor
    logits = []
    width = len(memory)
    for h in hidden:
        query, key, value, b, a = (
            torch.cat([embeddings[token], h]) @ projection
        ).split([width, width, memory.size(1), 1, 1])
        key = F.normalize(key, dim=0)
        decayed = a.sigmoid() * memory
        memory = decayed + b.sigmoid() * torch.outer(key, value - key @ decayed)
        read = F.rms_norm(query @ memory, (memory.size(1),)) @ output
        z = h @ lm + read @ bias
        token = z.argmax()
        logits.append(z)
    return torch.stack(logits), memory


def exercise_linear_spec():
    g = torch.Generator().manual_seed(47)
    state, *args = [
        torch.randn(a, b, generator=g)
        for a, b in [(3, 3), (5, 4), (8, 2), (6, 11), (3, 2), (2, 8), (4, 8)]
    ]
    z, _ = linear_spec(state, args[0], 2, *args[1:])
    blank, _ = linear_spec(torch.zeros_like(state), args[0], 2, *args[1:])
    return {
        "draft": z.argmax(-1).tolist(),
        "memory_logit_delta": float((z - blank).norm()),
    }
