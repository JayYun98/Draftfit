"""Small full-batch experiments; each objective returns loss and output derivatives."""

from bisect import bisect_right
from math import dist, exp, log, log1p, sqrt


def entropy(row):
    return -sum(p * log(p) for p in row if p)


def fit(features, objective, steps=128, rate=0.08):
    """Fit a single affine head from zero. Keep parameters local to the run."""
    if not features or steps < 1 or rate <= 0:
        raise ValueError("Need data, positive steps and learning rate")
    slope = bias = 0.0
    for step in range(steps + 1):
        outputs = [slope * x + bias for x in features]
        loss, grad = objective(outputs)
        if step == 0:
            initial = loss
        if step == steps:
            return {
                "steps": steps,
                "initial": initial,
                "final": loss,
                "outputs": outputs,
            }
        slope -= rate * sum(x * g for x, g in zip(features, grad, strict=True))
        bias -= rate * sum(grad)


def binary(logit):
    return 1 / (1 + exp(-logit)) if logit >= 0 else exp(logit) / (1 + exp(logit))


def cross_entropy(logit, label):
    return max(logit, 0.0) - label * logit + log1p(exp(-abs(logit)))


def kl(p, q):
    return sum(a * log(a / b) for a, b in zip(p, q, strict=True) if a)


def smooth(error):
    if abs(error) <= 1:
        return error**2 / 2, error
    return abs(error) - 0.5, 1.0 if error > 0 else -1.0


def latent_objective(predicted, frozen):
    """NextLat auxiliary terms: scalar latent, frozen binary projection [h, 0]."""
    loss = 0.0
    gradient = []
    for h, teacher in zip(predicted, frozen, strict=True):
        p, q = binary(teacher), binary(h)
        distance, g = smooth(h - teacher)
        loss += distance + cross_entropy(h, p) - entropy([p, 1 - p])
        gradient.append((g + q - p) / len(frozen))
    return loss / len(frozen), gradient


def nextlat():
    return fit(
        [-0.8, -0.4, 0.4, 0.8], lambda h: latent_objective(h, [-1.0, -0.55, 0.45, 1.0])
    )


def mtp_objective(logits, target, decay=0.7):
    """RA-RT Eq. 11 on frozen rollout distributions, vocabulary size two."""
    loss = 0.0
    gradient = []
    for i, (z, p) in enumerate(zip(logits, target, strict=True)):
        q = binary(z)
        loss += decay**i * (cross_entropy(z, p) - entropy([p, 1 - p]))
        gradient.append(decay**i * (q - p))
    return loss, gradient


def ra_rt():
    return fit(
        [1.0, -0.5, 0.25, -0.75], lambda z: mtp_objective(z, [0.9, 0.3, 0.6, 0.2])
    )


def verifier_labels(draft, teacher, calibration, epsilon=1e-6):
    """Draft Forcing Eqs. 3.6–3.7; calibration is a fixed training error sample."""
    if not calibration:
        raise ValueError("Need calibration errors")
    ordered = sorted(calibration)
    labels = []
    for x, y in zip(draft, teacher, strict=True):
        error = dist(x, y) / sqrt(sum(v * v for v in y) + len(y) * epsilon)
        labels.append(1 - bisect_right(ordered, error) / len(ordered))
    return labels


def draft_forcing():
    labels = verifier_labels(
        [[0.1], [0.6], [0.9], [1.0]], [[1.0]] * 4, [0.05, 0.2, 0.35, 0.6]
    )

    def objective(scores):
        values = [smooth(x - y) for x, y in zip(scores, labels)]
        return sum(v for v, _ in values) / len(values), [
            g / len(values) for _, g in values
        ]

    result = fit([-1.0, -0.5, 0.5, 1.0], objective)
    return {**result, "targets": labels}


def visual_scores(image, text, reference):
    """Rank paired KL in a fixed empirical reference; discount uncertain targets."""
    if not reference:
        raise ValueError("Need corpus KL samples")
    ordered = sorted(reference)
    return [
        exp(-entropy(p)) * bisect_right(ordered, kl(p, q)) / len(reference)
        for p, q in zip(image, text, strict=True)
    ]


def mm_objective(logits, labels, visual, smoothing=0.5, bonus=1.0):
    """MMFlash Eqs. 2–4. Do not differentiate through survival or difficulty."""
    survival = 1.0
    loss = 0.0
    gradient = []
    for z, y, score in zip(logits, labels, visual, strict=True):
        p = binary(z)
        q = p if y else 1 - p
        survival *= smoothing + (1 - smoothing) * q
        weight = survival * (1 + bonus * score * (1 - q))
        loss += weight * cross_entropy(z, y)
        gradient.append(weight * (p - y))
    return loss, gradient


def mmflash():
    scores = visual_scores(
        [[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.95, 0.05]],
        [[0.6, 0.4], [0.7, 0.3], [0.4, 0.6], [0.4, 0.6]],
        [0.01, 0.1, 0.3, 0.5],
    )

    def objective(z):
        return mm_objective(z, [1, 0, 1, 0], scores)

    return {**fit([1.0, -0.75, 0.25, -1.0], objective), "visual": scores}
