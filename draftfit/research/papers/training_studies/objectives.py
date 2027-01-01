"""Last axis is vocabulary; penultimate axis is draft position."""

import torch
from torch.nn import functional as F

from ._tiny import compare_blocks, cross_entropy, fit, overlap


def acceptance_loss(logits, teacher, window, *, greedy=False):
    """Mean negative EAL over overlapping full windows. Teacher is a probability tensor."""
    p = teacher.detach()
    q = logits.softmax(-1)
    a = (
        q.gather(-1, p.argmax(-1, keepdim=True)).squeeze(-1)
        if greedy
        else overlap(p, q)
    )
    if not 1 <= window <= a.shape[-1]:
        raise ValueError("window must fit the sequence")
    return -a.unfold(-1, window, 1).cumprod(-1).sum(-1).mean()


def exercise_acceptance():
    return compare_blocks(
        lambda t, z, p: acceptance_loss(z, p, 3), lambda t, z, p: cross_entropy(z, p)
    )


def tvp(logits, teacher, beta):
    """Power divergence per position, including the logarithmic limit."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    p = teacher.detach()
    gap = (p.log() - logits.log_softmax(-1)).relu()
    penalty = gap if beta == 0 else -torch.expm1(-beta * gap) / beta
    return (p * penalty).sum(-1)


def exercise_tvp():
    weights = torch.exp(-torch.arange(3) / 4)

    def objective(t, z, p):
        return (weights * tvp(z, p, min(1, (t - 1) / 96))).mean()

    return compare_blocks(objective, lambda t, z, p: (weights * tvp(z, p, 1)).mean())


def soft_mtp(ntp, future, head, labels):
    """Aligned hidden rows, [V,D] shared head and one hard label per row.

    Future rows must already be shifted to predict the same labels as NTP.
    """
    routed = ntp + (future.detach() - future)
    labels = labels.reshape(-1)
    return F.cross_entropy(
        routed.reshape(-1, head.size(1)) @ head.T, labels
    ) + F.cross_entropy(future.reshape(-1, head.size(1)) @ head.T, labels)


def exercise_soft_mtp():
    g = torch.Generator().manual_seed(55)
    x = torch.randn(72, 4, generator=g)
    head = torch.randn(6, 4, generator=g)
    teacher = x + 0.3 * torch.randn(x.shape, generator=g)
    p = (teacher @ head.T).softmax(-1)
    labels = torch.multinomial(p[:48], 1, generator=g).flatten()

    def score(w):
        return overlap(p[48:], (x[48:] @ w @ head.T).softmax(-1)).mean()

    def arm(soft):
        def loss(t, w):
            future = x[:48] @ w
            if soft:
                return soft_mtp(teacher[:48], future, head, labels)
            return F.cross_entropy(future @ head.T, labels)

        return fit([torch.zeros(4, 4)], loss, score)

    return {"steps": 120, "soft_overlap": arm(True), "hard_overlap": arm(False)}


def _picked(rows, tokens):
    return rows.gather(-1, tokens[..., None]).squeeze(-1)


def _reach(p, q, tokens):
    a = (_picked(p, tokens) / _picked(q, tokens)).clamp_max(1)
    return torch.cat(
        (torch.ones_like(a[..., :1]), a[..., :-1].cumprod(-1)), -1
    ).detach()


def mdraft(logits, teachers, tokens, alpha=0.9):
    """One [T,V] draft, verifier probabilities [K,T,V], sampled blocks [K,T]."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    p = teachers.detach()
    target = ((1 - alpha) * p.log() + alpha * p.mean(0).log()).log_softmax(-1)
    logq = logits.log_softmax(-1)
    q = logq.exp()
    reach = _reach(p, q.expand_as(p), tokens)
    kl = (q * (logq - target)).sum(-1)
    return (kl * reach / reach.sum(-1, keepdim=True)).sum(-1).mean()


def fredraft(logits, teacher, tokens, beta=0.5):
    """Negative EAL gradient surrogate, full support. Value is not negative EAL."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    p = teacher.detach()
    logq = logits.log_softmax(-1)
    q = logq.exp()
    reach = _reach(p, q, tokens)
    dense = (q - p).relu().sum(-1)
    credit = reach * (1 - dense.detach())
    future = credit.flip(-1).cumsum(-1).flip(-1) - credit
    diff = _picked(q - p, tokens)
    sampled = beta * reach * (diff > 0) - future * (diff < 0)
    return ((1 - beta) * reach * dense + sampled * _picked(logq, tokens)).sum(-1).mean()


def _prefix_fit(loss_fn, control):
    """Two-slot independent proposal against a prefix-dependent Markov verifier."""
    first = torch.tensor([0.65, 0.25, 0.1])
    transitions = torch.tensor([[0.8, 0.15, 0.05], [0.05, 0.65, 0.3], [0.1, 0.1, 0.8]])

    def score(z):
        a, b = z.softmax(-1)
        return (torch.minimum(first, a) * (1 + overlap(transitions, b))).sum()

    def arm(fn):
        g = torch.Generator().manual_seed(39)

        def step(t, z):
            y = torch.multinomial(z.detach().softmax(-1), 16, True, generator=g).T
            p = torch.stack((first.expand(len(y), -1), transitions[y[:, 0]]), 1)
            return fn(z, p, y)

        return fit([torch.zeros(2, 3)], step, score)

    return {
        "steps": 120,
        "method_exact_eal": arm(loss_fn),
        "control_exact_eal": arm(control),
    }


def exercise_mdraft():
    return _prefix_fit(mdraft, lambda z, p, y: mdraft(z, p, y, 0))


def exercise_fredraft():
    return _prefix_fit(
        lambda z, p, y: fredraft(z.expand_as(p), p, y),
        lambda z, p, y: cross_entropy(z, p),
    )


def specopd_tree(length, anchors, width):
    """Return visible edges and pre-token logit rows for packed fixed-width branches."""
    if width < 1 or not anchors or min(anchors) < 0 or max(anchors) >= length:
        raise ValueError("expected valid anchors and positive width")
    size = length + len(anchors) * width
    visible = torch.zeros(size, size, dtype=torch.bool)
    visible[:length, :length] = torch.ones(length, length, dtype=torch.bool).tril()
    rows = []
    for i, anchor in enumerate(anchors):
        start = length + i * width
        branch = slice(start, start + width)
        visible[branch, : anchor + 1] = True
        visible[branch, branch] = torch.ones(width, width, dtype=torch.bool).tril()
        rows.append([anchor, *range(start, start + width - 1)])
    return visible, torch.tensor(rows)


def specopd_loss(draft_logits, packed_logits, rows, vocab):
    """E2E-TV for unique draft-to-teacher vocabulary indices; retain outside mass."""
    p = packed_logits.detach()[rows].softmax(-1)[..., vocab]
    a = overlap(p, draft_logits.softmax(-1))
    return (1 - a.cumprod(-1)).mean()


def exercise_specopd():
    g = torch.Generator().manual_seed(52)
    mask, rows = specopd_tree(7, [1, 3, 6], 3)
    table = torch.randn(6, 4, generator=g)
    ref = torch.arange(7) % 6
    features = table[ref[rows[:, 0]]]
    head = torch.randn(4, 6, generator=g)
    vocab = torch.arange(5)

    def verify(tokens):
        h = table[torch.cat([ref, tokens.flatten()])]
        return ((h @ h.T / 2).masked_fill(~mask, -torch.inf).softmax(-1) @ h) @ head

    def arm(on_policy):
        rng = torch.Generator().manual_seed(7)

        def step(t, w):
            z = (features @ w).reshape(3, 3, 5)
            y = torch.multinomial(
                z.detach().flatten(0, 1).softmax(-1), 1, generator=rng
            )
            if not on_policy:
                y = verify(torch.zeros_like(y))[rows].argmax(-1)
            return specopd_loss(z, verify(y), rows, vocab)

        def score(w):
            z = (features @ w).reshape(3, 3, 5)
            return 1 - specopd_loss(z, verify(z.argmax(-1)), rows, vocab)

        return fit([torch.zeros(4, 15)], step, score)

    return {
        "steps": 120,
        "on_policy_prefix_overlap": arm(True),
        "fixed_branch_prefix_overlap": arm(False),
    }


def cord_joint(student, teacher, alpha=0.6):
    """Maximal coupling matrix [..., original token, emitted token]. Positive probability rows."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    mixed = ((1 - alpha) * student.log() + alpha * teacher.log()).softmax(-1)
    same = torch.minimum(student, mixed)
    rejected = student - same
    residual = mixed - same
    normalizer = residual.sum(-1, keepdim=True).clamp_min(
        torch.finfo(student.dtype).tiny
    )
    return torch.diag_embed(same) + rejected.unsqueeze(-1) * (
        residual / normalizer
    ).unsqueeze(-2)


def exercise_cord():
    p = torch.tensor([[0.05, 0.15, 0.8], [0.2, 0.4, 0.4], [0.1, 0.8, 0.1]])

    def arm(alpha):
        rng = torch.Generator().manual_seed(123)

        def step(t, z):
            q = z.softmax(-1)
            joint = cord_joint(q.detach()[0], p[0], alpha)
            state = torch.multinomial(joint.flatten(), 16, True, generator=rng) % 3
            kl = (q * (z.log_softmax(-1) - p.log())).sum(-1)
            return kl[0] + kl[state].mean()

        return fit(
            [torch.tensor([[2.0, 1.0, -3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])],
            step,
            lambda z: p[0] @ overlap(p, z.softmax(-1)),
        )

    return {"steps": 120, "coupled_overlap": arm(0.6), "student_only_overlap": arm(0.0)}
