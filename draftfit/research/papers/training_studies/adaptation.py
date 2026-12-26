"""Frozen feature adaptation, joint training and structured pruning."""

import math

import torch
from torch.nn import functional as F

from ._tiny import cross_entropy, fit, overlap


def eda_scores(reference, answers, answer_mask, rank, quantile=0.95):
    """PCA fit on [N,D] general states; per-answer squared Mahalanobis quantile."""
    mean = reference.mean(0)
    _, s, vh = torch.linalg.svd(reference - mean, full_matrices=False)
    if not 1 <= rank <= len(s) or s[rank - 1] <= 0 or not answer_mask.any(-1).all():
        raise ValueError("need nondegenerate axes and answer tokens")
    scores = (((answers - mean) @ vh[:rank].T / s[:rank]) ** 2).sum(-1) * (
        len(reference) - 1
    )
    return torch.stack(
        [torch.quantile(row[mask], quantile) for row, mask in zip(scores, answer_mask)]
    )


def eda_mix(hidden, shared, private, router):
    """Mix frozen shared and trainable private FFN outputs, routing per token."""
    gates = (hidden @ router).softmax(-1)
    return gates[..., :1] * shared + gates[..., 1:] * private


def exercise_eda():
    g = torch.Generator().manual_seed(54)
    ref = torch.randn(64, 4, generator=g)
    x = torch.randn(48, 5, 4, generator=g)
    x[::2, :, 0] += 3
    mask = torch.ones(32, 5, dtype=torch.bool)
    mask[:, 0] = False
    selected = eda_scores(ref, x[:32], mask, 4).topk(16).indices
    shared = x @ torch.randn(4, 6, generator=g)
    specialized = x @ torch.randn(4, 6, generator=g)
    p = torch.where(x[..., :1] > 1.5, specialized, shared).softmax(-1)

    def arm(idx):
        def predict(w, r):
            return eda_mix(x, shared, x @ w, r)

        def loss(t, w, r):
            return cross_entropy(predict(w, r)[idx, 1:], p[idx, 1:])

        return fit(
            [torch.zeros(4, 6), torch.zeros(4, 2)],
            loss,
            lambda w, r: overlap(p[32::2], predict(w, r)[32::2].softmax(-1)).mean(),
        )

    return {
        "steps": 120,
        "tail_overlap": arm(selected),
        "random_overlap": arm(torch.randperm(32, generator=g)[:16]),
    }


def merge_attention(main, branch):
    """Combine (partial output, log partition) pairs, one finite partition per row."""
    a, left = main
    b, right = branch
    total = torch.logaddexp(left, right)
    return a * (left - total).exp()[..., None] + b * (right - total).exp()[..., None]


def cotrain(policy_loss, taps, draft_loss, weight=1.0):
    return policy_loss + weight * draft_loss(*(h.detach() for h in taps))


def exercise_cotrain():
    g = torch.Generator().manual_seed(859)
    x = torch.randn(64, 4, generator=g)
    reward = x @ torch.randn(4, 5, generator=g)
    initial = [torch.eye(4), torch.zeros(4, 5)]
    policy_head = torch.randn(4, 5, generator=g)

    def run(weight):
        rng = torch.Generator().manual_seed(78)

        def step(t, w, d):
            h = x[:48] @ w
            logp = (h @ policy_head).log_softmax(-1)
            y = torch.multinomial(logp.detach().exp(), 1, generator=rng)
            rl = -(logp.gather(1, y) * reward[:48].gather(1, y)).mean()
            return cotrain(
                rl, [h], lambda tap: F.cross_entropy(tap @ d, y[:, 0]), weight
            )

        def score(w, d):
            h = x[48:] @ w
            return overlap((h @ policy_head).softmax(-1), (h @ d).softmax(-1)).mean()

        return fit(initial, step, score)

    return {"steps": 120, "joint_overlap": run(1.0), "frozen_overlap": run(0.0)}


def hard_concrete(log_alpha, uniform, temperature=2 / 3):
    """Sample a stretched gate and return its analytic nonzero probability."""
    z = ((uniform.logit(eps=1e-7) + log_alpha) / temperature).sigmoid()
    return (1.2 * z - 0.1).clamp(0, 1), (
        log_alpha - temperature * math.log(0.1 / 1.1)
    ).sigmoid()


def t2d_shape(layers, heads, channels, queries_per_group):
    """Expected active layers, query heads and active-layer mean FFN width."""
    return torch.stack(
        (
            layers.sum(),
            heads.sum() * queries_per_group,
            layers @ channels.sum(-1) / layers.sum(),
        )
    )


def t2d_objective(
    ce,
    relative_latency,
    previous,
    reference,
    dual,
    *,
    smoothing=0.1,
    latency_weight=1.0,
):
    smoothed = previous.detach() * (1 - smoothing) + smoothing * ce
    violation = (1 - reference / smoothed.clamp_min(torch.finfo(ce.dtype).tiny)).relu()
    loss = (
        ce
        + latency_weight * relative_latency
        + dual[0] * violation
        + dual[1] * violation.square()
    )
    return loss, smoothed.detach(), violation.detach()


def exercise_t2d():
    g = torch.Generator().manual_seed(34)
    x = torch.randn(48, 6, generator=g)
    original = torch.randn(6, 4, generator=g)
    original[2:] *= 0.05
    target = (x @ original).argmax(-1)

    def run(price):
        rng = torch.Generator().manual_seed(48)
        dual = torch.zeros(2)
        ema = torch.tensor(0.0)

        def loss(t, log_alpha, w):
            nonlocal ema, dual
            gate, prob = hard_concrete(log_alpha, torch.rand(6, generator=rng))
            ce = F.cross_entropy((x * gate) @ w, target)
            shape = t2d_shape(torch.ones(1), torch.ones(1), prob[None], 1)
            relative = (shape.sum() - 8).mul(0.2).exp()
            total, ema, gap = t2d_objective(
                ce, relative, ema, 0.45, dual, latency_weight=price
            )
            dual = (dual + 0.02 * gap).clamp_max(2)
            return total

        return fit(
            [torch.ones(6), original],
            loss,
            lambda a, w: hard_concrete(a, torch.full_like(a, 0.5))[1].sum(),
        )

    return {
        "steps": 120,
        "priced_expected_width": run(1.0),
        "no_price_expected_width": run(0.0),
    }


def fact_loss(step, features, tokens, readout, horizon, decay=0.5):
    """features: [B,R+1,D], tokens: [B,R,D] recorded token embeddings."""
    if not 1 <= horizon < features.size(1) or decay < 0:
        raise ValueError("invalid horizon or decay")
    state = features[:, 0].detach()
    losses = []
    for i in range(horizon):
        state = step(state, tokens[:, i])
        gold = features[:, i + 1].detach()
        proxy = readout(gold).detach().softmax(-1)
        losses.append(
            F.smooth_l1_loss(state, gold) + 0.1 * cross_entropy(readout(state), proxy)
        )
    weights = state.new_tensor([decay**i for i in range(horizon)])
    return weights @ torch.stack(losses) / weights.sum()


def exercise_fact():
    g = torch.Generator().manual_seed(811)
    tokens = torch.randn(48, 3, 4, generator=g)
    states = [torch.randn(48, 4, generator=g)]
    head = torch.randn(4, 7, generator=g)
    dynamics = torch.randn(8, 4, generator=g) * 0.45
    for token in tokens.unbind(1):
        states.append((torch.cat([states[-1], token], -1) @ dynamics).tanh())
    features = torch.stack(states, 1)

    def readout(x):
        return F.rms_norm(x, (4,)) @ head

    def arm(horizon):
        def step(w, h, y):
            return torch.cat([h, y], -1) @ w

        def loss(t, w):
            return fact_loss(
                lambda h, y: step(w, h, y), features[:32], tokens[:32], readout, horizon
            )

        def metric(w):
            h = features[32:, 0]
            for token in tokens[32:].unbind(1):
                h = step(w, h, token)
            return F.mse_loss(h, features[32:, -1])

        return fit([torch.zeros(8, 4)], loss, metric)

    return {"steps": 120, "rollout_final_mse": arm(3), "single_final_mse": arm(1)}


def clustered_logits(h, head, clusters, centroids, keep):
    """Precomputed [clusters,size] token IDs, [V,D] drafter head. Project selected rows only."""
    indices = clusters[(h @ centroids.T).topk(keep).indices].flatten(-2)
    scores = (h.unsqueeze(-2) * head[indices]).sum(-1)
    return h.new_full((*h.shape[:-1], len(head)), -torch.inf).scatter(
        -1, indices, scores
    )


def gemma_mtp_loss(step, state, inputs, target):
    """Recursive teacher forcing with frozen next-position target probabilities."""
    losses = []
    for token, p in zip(inputs.unbind(1), target.unbind(1), strict=True):
        state, z = step(state, token)
        losses.append(0.5 * (p.detach() - z.softmax(-1)).abs().sum(-1).mean())
    return 0.4 * sum(losses)


def exercise_gemma():
    g = torch.Generator().manual_seed(123)
    head = torch.randn(8, 4, generator=g)
    clusters = head[:, 0].argsort().view(4, 2)
    centers = head[clusters].mean(1)
    start = torch.randn(32, 4, generator=g)
    inputs = torch.randn(32, 3, 4, generator=g)
    state = start
    target = []
    for y in inputs.unbind(1):
        state = (0.6 * state + y).tanh()
        target.append((state @ head.T).softmax(-1))
    p = torch.stack(target, 1)
    initial = [torch.eye(4), torch.eye(4)]

    def evaluate(a, b, sl):
        def step(h, y):
            h = (h @ a + y @ b).tanh()
            return h, clustered_logits(h, head, clusters, centers, 3)

        return gemma_mtp_loss(step, start[sl], inputs[sl], p[sl])

    def score(a, b):
        return evaluate(a, b, slice(24, None)) / 1.2

    return {
        "steps": 120,
        "initial_tv": float(score(*initial)),
        "adapted_tv": fit(initial, lambda t, a, b: evaluate(a, b, slice(24)), score),
    }


def dmtp_block(embeddings, mtp_hidden, down, up):
    """Add the v2 residual exclusively to slot 1 of [anchor,T1,MASK,...]."""
    h = F.rms_norm(mtp_hidden.detach(), (mtp_hidden.size(-1),))
    out = embeddings.clone()
    out[..., 1, :] = out[..., 1, :] + h @ down @ up
    return out


def exercise_dmtp():
    g = torch.Generator().manual_seed(88)
    x = torch.randn(64, 4, 5, generator=g)
    h = torch.randn(64, 5, generator=g)
    head = torch.randn(5, 8, generator=g)
    down = torch.randn(5, 2, generator=g)
    up = torch.zeros(2, 5)

    def predict(a, b):
        block = dmtp_block(x, h, a, b)
        return (block[:, 1:2] + block[:, 2:]) @ head

    p = predict(
        torch.randn(5, 2, generator=g), torch.randn(2, 5, generator=g) * 0.3
    ).softmax(-1)

    def metric(a, b):
        return overlap(p[48:], predict(a, b)[48:].softmax(-1)).mean()

    return {
        "steps": 120,
        "zero_overlap": float(metric(down, up)),
        "adapted_overlap": fit(
            [down, up],
            lambda t, a, b: cross_entropy(predict(a, b)[:48], p[:48]),
            metric,
        ),
    }
