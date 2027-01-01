"""CPU decisions from supplied profiles and completed verification observations."""

import math

import torch


def workload_control(
    *,
    plain_rate,
    slope,
    intercept,
    acceptance,
    ceiling,
    training_tokens,
    training_rate,
    supply,
    interference,
    elapsed,
    serving_spec,
    duties,
):
    """Contention regime, one calibrated concurrency. Return preferred mode, duty, net tokens."""

    def gain(a):
        return slope * a + intercept

    prefer_spec = gain(acceptance) > 1
    current = plain_rate * (gain(acceptance) if serving_spec else 1)
    projected = acceptance + 0.8 * (ceiling - acceptance)
    delta = plain_rate * max(1, gain(projected)) - current
    horizon = min(600, max(90, elapsed))
    best = 0.0, 0.0
    for duty in duties:
        if not 0 < duty <= 0.5:
            raise ValueError("expected a positive duty up to 0.5")
        rate = min(training_rate * duty, supply)
        if rate <= 0 or training_tokens <= 0 or ceiling <= acceptance:
            continue
        duration = training_tokens / rate
        cost = current * interference * min(duty, supply / training_rate) * duration
        net = delta * max(0, horizon - duration) - cost
        if net > best[1]:
            best = duty, net
    return prefer_spec, *best


def exercise_workload():
    profile = dict(
        plain_rate=100,
        slope=0.4,
        intercept=0.2,
        acceptance=1.5,
        ceiling=3.0,
        training_tokens=4000,
        training_rate=120,
        supply=40,
        interference=0.45,
        serving_spec=False,
        duties=[0.1, 0.25, 0.5],
    )
    short = workload_control(**profile, elapsed=60)
    long = workload_control(**profile, elapsed=300)
    return {
        "speculate": long[0],
        "short_duty": short[1],
        "long_duty": long[1],
        "projected_net_tokens": long[2],
    }


def rivet_route(weights, tau, delta, lower, upper):
    """Normalized native top-K probabilities in expert order. Preserve original mass."""
    k = weights.size(-1)
    if k == 1:
        return weights.clone()
    entropy = -torch.special.xlogy(weights, weights).sum(-1, keepdim=True) / math.log(k)
    threshold = (tau + delta * (2 * entropy - 1)).clamp(lower, upper)
    p, order = weights.sort(descending=True)
    previous = torch.cat([torch.zeros_like(p[..., :1]), p.cumsum(-1)[..., :-1]], -1)
    return torch.zeros_like(p).scatter(-1, order, p * (previous < threshold))


def rivet_bypass(
    residual,
    ffn,
    rounds,
    protected,
    budget,
    *,
    smoothing=0.8,
    penalty=0.2,
    low=0.5,
    high=0.8,
):
    """Replay per-request [round,layer,position,width] verifier tensors and (accepted, proposed)."""
    if not rounds:
        raise ValueError("need verifier evidence")
    deviation = 0.0
    for i, (a, g) in enumerate(rounds):
        if not 0 <= a <= g < ffn.size(2):
            raise ValueError("expected verification through the bonus position")
        y = (1 + a) / (g + 1)
        f = ffn[i, :, : a + 1].norm(dim=-1)
        u = residual[i, :, : a + 1].norm(dim=-1)
        contribution = (f / (u + f + 1e-8)).mean(-1)
        if i == 0:
            avg, mu = y, contribution
        else:
            deviation = smoothing * deviation + (1 - smoothing) * abs(y - avg)
            avg = smoothing * avg + (1 - smoothing) * y
            mu = smoothing * mu + (1 - smoothing) * contribution
    reliability = avg - penalty * deviation
    eligible = [i for i in mu.argsort().tolist() if i not in protected]
    count = max(0, budget + int(reliability > high) - int(reliability < low))
    return eligible[:count], reliability


def exercise_rivet():
    f = torch.tensor([0.01, 0.5, 0.02, 0.4, 0.7]).view(1, 5, 1, 1).expand(2, 5, 4, 1)
    bypass, reliability = rivet_bypass(
        torch.ones_like(f), f, [(3, 3), (2, 3)], {0, 4}, 0
    )
    p = torch.tensor([[0.02, 0.01, 0.96, 0.01], [0.25, 0.25, 0.25, 0.25]])
    routed = rivet_route(p, 0.75, 0.15, 0.5, 0.95)
    return {
        "bypass": bypass,
        "reliability": reliability,
        "counts": (routed > 0).sum(-1).tolist(),
        "retained": routed.sum(-1).tolist(),
    }


def spirit_zoom(windows, radius, smoothing, bounds):
    """(ratio, committed tokens, seconds, length factor); supplied per-ratio CI radii."""
    groups = {}
    ema = None
    for ratio, count, elapsed, correction in windows:
        score = count / elapsed * correction
        ema = score if ema is None else smoothing * score + (1 - smoothing) * ema
        groups.setdefault(ratio, []).append(ema)
    means = {r: sum(x) / len(x) for r, x in groups.items()}
    best = max(means, key=means.get)
    unresolved = [
        r for r, m in means.items() if m + radius[r] >= means[best] - radius[best]
    ]
    left = max((r for r in unresolved if r < best), default=bounds[0])
    right = min((r for r in unresolved if r > best), default=bounds[1])
    challenger = ((left if best - left >= right - best else right) + best) / 2
    return best, (left, right), challenger


def exercise_spirit():
    observations = [
        (0.2, 80, 1, 1),
        (0.4, 88, 1, 1.1),
        (0.5, 79, 1, 1.2),
        (0.7, 45, 1, 1.3),
    ]
    best, interval, next_ratio = spirit_zoom(
        observations, {r: 9 for r, *_ in observations}, 0.85, (0.1, 0.8)
    )
    return {"incumbent": best, "bracket": list(interval), "probe": next_ratio}
