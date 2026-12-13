"""Read-only target state selection and offline feature compression."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ._tiny import fit


def dfly2(block, query, latents, selected, near, down, key_up, value_up):
    """One paired layer; latents end at the committed context boundary."""
    if (
        not 0 <= near <= len(latents)
        or ((selected < 0) | (selected >= len(latents))).any()
    ):
        raise ValueError("invalid target positions")
    positions = torch.cat(
        [selected, torch.arange(len(latents) - near, len(latents))]
    ).unique()
    source = torch.cat([latents[positions].detach(), block @ down])
    key, value = source @ key_up, source @ value_up
    return (query @ key.T / math.sqrt(key.size(-1))).softmax(-1) @ value


def exercise_dfly2(target_indices=(14, 23, 2, 1)):
    """Replay a target selection against separately generated latent and draft tensors."""
    g = torch.Generator().manual_seed(33)
    block, query, latents, down, k, v = [
        torch.randn(a, b, generator=g)
        for a, b in [(3, 4), (3, 4), (24, 2), (4, 2), (2, 4), (2, 4)]
    ]

    def read(indices):
        return dfly2(block, query, latents, indices, 4, down, k, v)

    chosen = torch.tensor(target_indices, dtype=torch.long)
    full = read(torch.arange(24))
    return {
        "target_indices": chosen.tolist(),
        "shared_error": float((read(chosen) - full).norm()),
        "near_only_error": float((read(chosen[:0]) - full).norm()),
    }


def hidraft(queries, keys, page_size, local, far_pages):
    """[heads,Q,D] last committed queries, [heads,N,D] target keys.

    Return original indices into unrotated draft KV, and new contiguous RoPE slots.
    """
    n = keys.size(1)
    if page_size < 1 or far_pages < 0 or not 0 <= local <= n or queries.size(1) > n:
        raise ValueError("invalid window")
    scores = queries @ keys.transpose(1, 2) / math.sqrt(keys.size(-1))
    future = torch.arange(n)[None, :] > torch.arange(n - queries.size(1), n)[:, None]
    mass = scores.masked_fill(future, -torch.inf).softmax(-1).sum((0, 1))
    far = n - local
    pages = F.pad(mass[:far], (0, -far % page_size)).reshape(-1, page_size).sum(-1)
    chosen = pages.topk(min(far_pages, len(pages))).indices.sort().values
    old = (chosen[:, None] * page_size + torch.arange(page_size)).flatten()
    index = torch.cat([old[old < far], torch.arange(far, n)])
    return index, torch.arange(len(index))


def exercise_hidraft():
    g = torch.Generator().manual_seed(178)
    k = torch.randn(2, 32, 4, generator=g)
    q = 3 * k[:, 8:10]
    idx, slots = hidraft(q, k, 4, 8, 2)
    return {
        "indices": idx.tolist(),
        "slots": slots.tolist(),
        "far_hits": int(((idx >= 8) & (idx < 10)).sum()),
    }


@dataclass(frozen=True)
class SpecZip:
    mean: torch.Tensor
    basis: torch.Tensor
    sigma: torch.Tensor
    bits: torch.Tensor

    @classmethod
    def calibrate(cls, reference, budget):
        """Integer reverse water filling by ranking marginal Gaussian distortion drops."""
        mean = reference.double().mean(0)
        _, s, vh = torch.linalg.svd(reference.double() - mean, full_matrices=False)
        if len(reference) < 2 or not 0 <= budget <= 8 * len(s):
            raise ValueError("invalid PCA budget")
        sigma = s / math.sqrt(len(reference) - 1)
        gain = sigma.square()[:, None] * 4.0 ** (-torch.arange(8))
        selected = gain.flatten().argsort(descending=True, stable=True)[:budget] // 8
        bits = torch.bincount(selected, minlength=len(s))
        return cls(mean.to(reference), vh.T.to(reference), sigma.to(reference), bits)

    def encode(self, x):
        """Logical uint8 codes on active axes, without bit packing."""
        active = self.bits > 0
        levels = 2 ** self.bits[active] - 1
        limit = (3 * self.sigma[active]).clamp_min(torch.finfo(x.dtype).tiny)
        z = (x - self.mean) @ self.basis[:, active]
        return ((z / limit).clamp(-1, 1).add(1) * 0.5 * levels).round().to(torch.uint8)

    def coordinates(self, codes):
        active = self.bits > 0
        return (
            (2 * codes.to(self.mean) / (2 ** self.bits[active] - 1) - 1)
            * 3
            * self.sigma[active]
        )

    def folded(self, codes, weight):
        """Read reconstructed hidden @ weight directly in active coordinates."""
        return (
            self.coordinates(codes) @ (self.basis[:, self.bits > 0].T @ weight)
            + self.mean @ weight
        )

    def serve(self, x, weight):
        """Fold the retained projector into the weight; restore discarded mean as bias."""
        basis = self.basis[:, self.bits > 0]
        projected = basis @ (basis.T @ weight)
        return x @ projected + self.mean @ (weight - projected)


def exercise_speczip():
    g = torch.Generator().manual_seed(91)
    x = (
        torch.randn(80, 4, generator=g) * torch.tensor([2.0, 1.0, 0.5, 0.25])
    ) @ torch.randn(4, 12, generator=g)
    codec = SpecZip.calibrate(x[:64], 16)
    codes = codec.encode(x[:64])
    gold = x @ torch.randn(12, 3, generator=g)

    def arm(compressed, project=False):
        def objective(t, w):
            pred = codec.folded(codes, w) if compressed else x[:64] @ w
            return F.mse_loss(pred, gold[:64])

        def metric(w):
            y = codec.serve(x[64:], w) if project else x[64:] @ w
            return F.mse_loss(y, gold[64:])

        return fit([torch.zeros(12, 3)], objective, metric)

    return {
        "steps": 120,
        "bits": codec.bits.tolist(),
        "compressed_mse": arm(True),
        "projected_mse": arm(True, True),
        "full_mse": arm(False),
    }


def opq_score(original, quantized, eps=1e-8):
    """Sublayer output score, last axis is channel."""
    saliency = (original.abs() + eps).pow(1.5)
    weighted = (saliency * (original - quantized).square()).mean() / saliency.mean()
    outlier = (-weighted / (original.square().mean() + eps)).exp()
    logp = (original / 10).log_softmax(-1)
    kl = (logp.exp() * (logp - (quantized / 10).log_softmax(-1))).sum(-1).mean()
    cosine = F.cosine_similarity(original, quantized, dim=-1).mean()
    return 0.6 * outlier + 0.1 * (-kl).exp() + 0.15 * (1 + cosine)


def opq_allocate(scores, costs, budget):
    """Exact multiple-choice knapsack for small, integer storage budgets."""
    frontier = {0: (0.0, ())}
    for row, sizes in zip(scores, costs, strict=True):
        nxt = {}
        for used, (value, path) in frontier.items():
            for j, (score, cost) in enumerate(zip(row, sizes, strict=True)):
                if cost <= 0 or not isinstance(cost, int):
                    raise ValueError("expected positive integer size")
                total = used + cost
                if total <= budget and (
                    total not in nxt or value + score > nxt[total][0]
                ):
                    nxt[total] = value + score, path + (j,)
        frontier = nxt
    if not frontier:
        raise ValueError("no feasible assignment")
    return max(frontier.values())[1]


def exercise_opq():
    g = torch.Generator().manual_seed(32)
    x = torch.randn(32, 5, generator=g)
    bits = [2, 3, 4]
    scores = []
    for spread in (1.0, 4.0, 16.0):
        w = torch.randn(5, 8, generator=g)
        w[0, 0] = spread
        row = []
        for b in bits:
            scale = w.abs().max() / (2 ** (b - 1) - 1)
            row.append(float(opq_score(x @ w, x @ ((w / scale).round() * scale))))
        scores.append(row)
    choice = opq_allocate(scores, [bits] * 3, 9)
    return {
        "bits": [bits[j] for j in choice],
        "sum_score": sum(row[j] for row, j in zip(scores, choice)),
        "uniform_sum": sum(row[1] for row in scores),
    }
