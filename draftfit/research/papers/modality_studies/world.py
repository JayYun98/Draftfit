"""Short continuous-state verification and interactive video traces."""

from math import exp
from statistics import median

from .learning import fit


def couple(draft, target, noise, sigma, cutoff):
    """TS-DP, equal isotropic standard deviation; fixed cutoff variant."""
    if sigma <= 0 or not 0 <= cutoff <= 1:
        raise ValueError("Need positive scale and probability threshold")
    delta = [(x - y) / sigma for x, y in zip(draft, target, strict=True)]
    norm2 = sum(v * v for v in delta)
    projection = sum(x * y for x, y in zip(delta, noise, strict=True))
    ratio = exp(min(0.0, -0.5 * norm2 - projection))
    accepted = ratio >= cutoff
    if not accepted:
        noise = [z - 2 * projection * d / norm2 for z, d in zip(noise, delta)]
    center = draft if accepted else target
    return {
        "probability": ratio,
        "accepted": accepted,
        "sample": [m + sigma * z for m, z in zip(center, noise)],
    }


def ts_dp():
    return couple([2.0, 0.0], [0.0, 0.0], [1.0, 1.0], 1.0, 0.5)


def chunk_targets(frames, offset, time, shift, noise):
    """Next Forcing: scalar latent per frame, last-frame padding, flow targets."""
    if offset < 1 or not frames or shift <= 0 or not 0 <= time <= 1:
        raise ValueError("Invalid MCP shift or time")
    t = shift * time / (1 + (shift - 1) * time)
    future = [frames[min(i + offset, len(frames) - 1)] for i in range(len(frames))]
    return {
        "noisy": [(1 - t) * x + t * z for x, z in zip(future, noise, strict=True)],
        "velocity": [z - x for x, z in zip(future, noise)],
        "valid": [i + offset < len(frames) for i in range(len(frames))],
        "positions": list(range(offset, offset + len(frames))),
    }


def next_forcing():
    data = chunk_targets([1, 2, 3, 4, 5, 6], 2, 0.5, 3, [1, -1, 0, 1, 0, 0])
    n = sum(data["valid"])

    def flow(predictions):
        error = [v - y for v, y in zip(predictions, data["velocity"][:n], strict=True)]
        return sum(x * x for x in error) / n, [2 * x / n for x in error]

    return {**data, **fit(data["noisy"][:n], flow)}


def splice(cached, committed, deadlines, ready, generate):
    """Earliest continuation with available dependencies and playback coverage."""
    if not 0 <= committed <= len(cached):
        raise ValueError("Impossible committed boundary")
    for j in range(committed, len(cached) + 1):
        if j in ready and ready[j] <= deadlines[j]:
            return {"boundary": j, "latents": cached[:j] + generate(cached[:j])}
    return {"boundary": None, "latents": cached[:]}


def interactive():
    return splice(
        [0, 1, 2, 3],
        1,
        [0, 1, 2, 3, 4],
        {1: 2, 2: 2, 3: 2},
        lambda prefix: [prefix[-1] + 10 + j for j in range(4)],
    )


def weighted_reuse(steps, residuals, epsilon):
    """WAMotor Eq. 6 on supplied per-step rows of token residual vectors."""
    mid = median(map(abs, steps))
    if mid == 0:
        raise ValueError("Zero reference interval")
    errors = [
        (h / mid) ** 2 * max(sum(v * v for v in token) / len(token) for token in tokens)
        for h, tokens in zip(steps, residuals, strict=True)
    ]
    first = next((i for i, error in enumerate(errors) if error > epsilon), len(errors))
    return {"accepted": first, "errors": errors}


def wamotor():
    return weighted_reuse([0.1, 0.2, 0.1], [[[0.01], [0.08]]] * 3, 0.01)


def probe(draft, aligned, velocity, sigma, thresholds, regenerate):
    """SpecWM Eqs. 4–5, one-step refinement setting."""
    low, high = thresholds
    if low > high:
        raise ValueError("Inverted thresholds")
    clean = [x - sigma * v for x, v in zip(aligned, velocity, strict=True)]
    error = sum(abs(x - y) for x, y in zip(draft, clean, strict=True)) / (
        sum(map(abs, clean)) + 1e-6
    )
    if error < low:
        route, output = "accept", draft
    elif error < high:
        route, output = "refine", clean
    else:
        route, output = "reject", regenerate()
    return {"error": error, "route": route, "output": output}


def specwm():
    return probe([0.9], [1.1], [1.0], 0.1, [0.05, 0.15], lambda: [0.7])


def branch_attention(history, futures):
    """ShowNow split attention. Each branch contains scalar (logit, value) pairs."""
    shared = max(x for x, _ in history)
    normalizer = sum(exp(x - shared) for x, _ in history)
    weighted = sum(exp(x - shared) * v for x, v in history)
    outputs = {}
    for action, branch in futures.items():
        pivot = max(shared, max(x for x, _ in branch))
        scale = exp(shared - pivot)
        mass = normalizer * scale + sum(exp(x - pivot) for x, _ in branch)
        outputs[action] = (
            weighted * scale + sum(exp(x - pivot) * v for x, v in branch)
        ) / mass
    return outputs


def shownow():
    return branch_attention(
        [(1.0, 0.5), (2.0, 0.2)], {"left": [(2.0, -0.1)], "right": [(1.0, 0.1)]}
    )
