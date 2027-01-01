"""Small paired CPU fits. No global RNG, optimizer state, or file access."""

import torch


def fit(initial, loss, metric, *, steps=120, rate=0.04):
    """Adam with fresh moments per arm; closures own data and any sampling RNG."""
    params = [x.detach().clone().requires_grad_() for x in initial]
    first = [torch.zeros_like(x) for x in params]
    second = [torch.zeros_like(x) for x in params]
    for t in range(1, steps + 1):
        gradients = torch.autograd.grad(loss(t, *params), params)
        with torch.no_grad():
            for x, g, m, v in zip(params, gradients, first, second):
                m.lerp_(g, 0.1)
                v.lerp_(g.square(), 0.001)
                x.addcdiv_(
                    m / (1 - 0.9**t), (v / (1 - 0.999**t)).sqrt() + 1e-8, value=-rate
                )
    with torch.no_grad():
        return float(metric(*params))


def overlap(p, q):
    return torch.minimum(p, q).sum(-1)


def cross_entropy(logits, probabilities):
    return -(probabilities * logits.log_softmax(-1)).sum(-1).mean()


def compare_blocks(objective, control):
    """Shared capacity bottleneck, held-out anchors, frozen three-slot targets."""
    rng = torch.Generator().manual_seed(429)
    x = torch.randn(48, 3, 5, generator=rng)
    p = (torch.einsum("btd,tdv->btv", x, torch.randn(3, 5, 7, generator=rng))).softmax(
        -1
    )
    initial = torch.zeros(5, 7)

    def score(w):
        return overlap(p[32:], (x[32:] @ w).softmax(-1)).cumprod(-1).sum(-1).mean()

    def arm(fn):
        return fit([initial], lambda t, w: fn(t, x[:32] @ w, p[:32]), score)

    return {
        "steps": 120,
        "initial_eal": float(score(initial)),
        "method_eal": arm(objective),
        "control_eal": arm(control),
    }
