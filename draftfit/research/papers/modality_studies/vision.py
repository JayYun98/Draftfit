"""Patch selection, physical cache refresh, and prediction memories."""

from collections import Counter
from math import dist, exp, sqrt
from statistics import mean

from .learning import binary, cross_entropy, entropy, fit


def compress(patches, seeds, text_length):
    """One MSD assignment; caller supplies distinct sampled center indices."""
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not 0 <= i < len(patches) for i in seeds)
    ):
        raise ValueError("Choose distinct patch indices")
    clusters = [[] for _ in seeds]
    for patch in patches:
        nearest = min(range(len(seeds)), key=lambda i: dist(patch, patches[seeds[i]]))
        clusters[nearest].append(patch)
    centers = [
        (
            list(map(mean, zip(*group, strict=True)))
            if group
            else [0.0] * len(patches[seed])
        )
        for seed, group in zip(seeds, clusters)
    ]
    if len(seeds) == len(patches):
        centers = [list(p) for p in patches]
    return {
        "centers": centers,
        "text_positions": list(range(len(patches), len(patches) + text_length)),
    }


def msd():
    return compress([[1, 1], [3, 1], [9, 9], [9, 5]], [0, 2], 2)


def prune(attentions, motion, thresholds, budgets, slope=1.0):
    """SpecPrune-VLA Eqs. 5–11, one head, one pruning boundary."""
    if len(motion) != 6:
        raise ValueError("Expected translation and rotation")
    fine = motion[2] <= 0 and all(
        dist(v, [0] * 3) < limit
        for v, limit in zip((motion[:3], motion[3:]), thresholds, strict=True)
    )
    scores = [0.0] * len(attentions[0])
    for row in attentions:
        if len(row) != len(scores):
            raise ValueError("Patch set changed before pruning")
        order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
        weights = [binary(-slope * rank) for rank in range(1, len(row) + 1)]
        norm = sum(weights) * (entropy(row) + 1e-8)
        for index, weight in zip(order, weights):
            scores[index] = 0.8 * scores[index] + 0.2 * weight / norm
    kept = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[
        : budgets[int(fine)]
    ]
    return {"fine": fine, "kept": kept, "scores": scores}


def specprune():
    return prune(
        [[0.8, 0.15, 0.05], [0.28, 0.32, 0.4]],
        [0, 0, -0.01, 0, 0, 0],
        [0.1, 0.2],
        [1, 2],
    )


def token_lease(source, current, ages, changed, epsilon, limit=3):
    """GUIFlow Eqs. 4–5. Each aligned probe row holds a key and value vector."""
    if not 0 <= epsilon <= 1:
        raise ValueError("Invalid residual budget")
    refresh = set(changed)
    mass = []
    for i, (old, new, age) in enumerate(zip(source, current, ages, strict=True)):
        if age >= limit:
            refresh.add(i)
        deviations = [
            dist(x, y) / max(dist(x, [0] * len(x)), 1e-8 * sqrt(len(x)))
            for x, y in zip(old, new, strict=True)
        ]
        mass.append(max(deviations) ** 2)
    pending = sorted(set(range(len(mass))) - refresh, key=mass.__getitem__)
    budget = epsilon * sum(mass)
    while sum(mass[j] for j in pending) > budget:
        refresh.add(pending.pop())
    return {"refresh": sorted(refresh), "mass": mass, "reuse": sorted(pending)}


def guiflow():
    return token_lease(
        [([1], [1])] * 4, [([1], [x]) for x in (1, 1, 3, 1.1)], [3, 0, 0, 0], [1], 0.01
    )


def evidence(queries, layers, nominate, keep):
    """Per-patch symmetric int8 keys, single head, votes then mean score."""
    votes = Counter()
    total = Counter()
    for query, keys in zip(queries, layers, strict=True):
        scores = []
        for key in keys:
            scale = max(map(abs, key)) / 127 or 1.0
            scores.append(
                sum(
                    q * round(k / scale) * scale
                    for q, k in zip(query, key, strict=True)
                )
            )
        votes.update(
            sorted(range(len(keys)), key=scores.__getitem__, reverse=True)[:nominate]
        )
        total.update(dict(enumerate(scores)))
    return sorted(total, key=lambda j: (-votes[j], -total[j], j))[:keep]


def load_adaptive():
    layers = [[[3], [2], [1]], [[1], [2], [4]], [[0], [3], [1]]]
    return {"evidence": evidence([[1]] * 3, layers, 2, 1)}


class PredictionMemory:
    """RECAP: persistent U, request-local C/G; observations are top-k probabilities."""

    def __init__(self):
        self.rows = {}

    def reset_request(self):
        self.rows = {key: row for key, row in self.rows.items() if len(key) == 1}

    def observe(self, evaluated):
        batch = {}
        for context, row in evaluated:
            for length in range(1, min(3, len(context)) + 1):
                batch.setdefault(tuple(context[-length:]), dict(row))
        self.rows.update(batch)

    def lookup(self, context, width):
        keys = [tuple(context[-n:]) for n in range(min(len(context), 3), 0, -1)]
        found = [self.rows[k] for k in keys if k in self.rows]
        scores = Counter()
        for prior, row in zip((0.7, 0.2, 0.1), found):
            confidence = exp(-entropy(row.values()))
            for token, p in row.items():
                scores[token] += prior * confidence * p
        selected = scores.most_common(width)
        total = sum(p for _, p in selected)
        return {token: value / total for token, value in selected}


def recap():
    memory = PredictionMemory()
    memory.observe([("abx", {"red": 1.0}), ("cdx", {"blue": 0.8, "red": 0.2})])
    local = memory.lookup("cdx", 2)
    memory.reset_request()
    return {"local": local, "persistent": memory.lookup("cdx", 2)}


def routed_heads(late_only, add_early, full, remove_late, per_layer):
    """Rank conditional AL gains within layer, never across contexts."""
    early = [x - late_only for x in add_early]
    late = [full - x for x in remove_late]
    return [
        sorted(range(len(g)), key=g.__getitem__, reverse=True)[:per_layer]
        for g in (early, late)
    ]


def vishead():
    return {"visual_heads": routed_heads(3, [3.1, 3.9, 3.2], 5, [4, 4.9, 4.6], 1)}


def rerank(current, before, after, head, history):
    """ReCue: transport a root transition; fuse pool and history ranks."""
    post = [x + b - a for x, a, b in zip(current, before, after, strict=True)]
    scores = {
        k: sum(a * b for a, b in zip(w, post, strict=True)) for k, w in head.items()
    }
    hidden = sorted(scores, key=scores.__getitem__, reverse=True)
    fused = {
        k: 1 / rank + (1 / (1 + history.index(k)) if k in history else 0)
        for rank, k in enumerate(hidden, 1)
    }
    return {
        "post": post,
        "ranking": sorted(hidden, key=fused.__getitem__, reverse=True),
    }


def recue():
    return rerank(
        [1, 0], [1, 0], [1, 2], {"x": [1, 0], "y": [0, 1], "z": [0, -1]}, ["z", "y"]
    )


def joint_risks(target_text, draft_text, target_image, draft_image):
    """Paired rows at one answer prefix; retain the sign until after subtraction."""
    text = visual = total = 0.0
    for p, q, r, s in zip(
        target_text, draft_text, target_image, draft_image, strict=True
    ):
        text += abs(p - q)
        visual += abs((r - p) - (s - q))
        total += abs(r - s)
    return {"text": text / 2, "response": visual / 2, "joint": total / 2}


def joint_supervision():
    return joint_risks([0.9, 0.1], [0.4, 0.6], [0.7, 0.3], [0.7, 0.3])


def compact(system, turns, recent):
    """Retain complete turns, return source indices and dense draft positions."""
    if recent < 0:
        raise ValueError("Negative turn count")
    start = max(0, len(turns) - recent)
    source = list(range(system)) + list(
        range(system + sum(turns[:start]), system + sum(turns))
    )
    return {
        "gather": source,
        "positions": list(range(len(source))),
        "target_length": system + sum(turns),
    }


def rectify(features, visual_logits, labels):
    """VistaSpec rank-one reply calibration: fixed V and gates, train scalar U and c."""
    projected = []
    for row, z in zip(features, visual_logits, strict=True):
        centered = [v - mean(row) for v in row]
        projected.append(
            binary(z) * centered[0] / sqrt(mean(v * v for v in centered) + 1e-5)
        )

    def objective(residuals):
        loss = 0.0
        gradient = []
        for row, r, y in zip(features, residuals, labels, strict=True):
            # g0 = 0.5, so the fitted bias represents half the offset.
            q = binary(row[0] - r)
            loss += cross_entropy(row[0] - r, y)
            gradient.append((y - q) / len(labels))
        return loss / len(labels), gradient

    return fit(projected, objective)


def vistaspec():
    reply = rectify(
        [[0.2, 1], [0.1, 0.5], [-0.1, -0.5], [-0.2, -1]], [1, 0.5, 0.5, 1], [1, 1, 0, 0]
    )
    return {**compact(2, [5, 3, 4], 2), **reply}
