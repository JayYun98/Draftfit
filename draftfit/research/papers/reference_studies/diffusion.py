"""Block and continuous diffusion calculations."""

from math import log, sqrt

from .core import Example, distribution, ranked, require


def forcing(rows, uniforms):
    """Inverse-CDF targets with shared exogenous noise under teacher prefixes."""
    targets = []
    for row, u in zip(rows, uniforms, strict=True):
        require(0 <= u < 1)
        for i, p in enumerate(distribution(row)):
            u -= p
            if u < 0:
                targets.append(i)
                break
        else:
            raise ValueError("incomplete CDF")
    return targets


def chain_reward(gold):
    require(gold and all(0 <= p <= 1 for p in gold))
    mass = 1
    reward = 0
    for p in gold:
        mass *= p
        reward += mass
    return reward / len(gold)


def xpress(tokens, anchor, base, correction, steps):
    require(steps >= 0 and len(tokens) == len(base))
    for _ in range(steps):
        previous = [anchor] + tokens[:-1]
        tokens = [
            ranked([a + b for a, b in zip(row, correction[t], strict=True)])[0]
            for t, row in zip(previous, base)
        ]
    return tokens


def continuous(embedding, noise, alpha, radius):
    norm = sqrt(sum(x * x for x in embedding))
    require(0 < alpha < 1 and norm > 0 and radius > 0)
    return [
        alpha * radius * x / norm + sqrt(1 - alpha**2) * z
        for x, z in zip(embedding, noise, strict=True)
    ]


def stan(edges, nodes):
    return [[a, b, "|"] for a, b in edges] + [[x, x, "/"] for x in nodes]


def lenient(target, draft, epsilon):
    require(len(distribution(target)) == len(distribution(draft)) and epsilon >= 0)
    distance = 0.5 * sum(abs(x - y) for x, y in zip(target, draft))
    mixture = min(1, epsilon / distance) if distance else 0
    law = [(1 - mixture) * x + mixture * y for x, y in zip(target, draft)]
    return [law, sum(map(min, law, draft))]


def reveal(before, after):
    """Leave-one-revealed reduction in other positions' gold-token surprisal."""
    require(len(before) == len(after) and all(len(row) == len(before) for row in after))
    gains = [
        sum(log(new / old) for j, (old, new) in enumerate(zip(before, row)) if i != j)
        for i, row in enumerate(after)
    ]
    return ranked(gains)


def markov_gap(joint):
    """Conditional mutual information I(earlier; next | previous) from sparse counts."""
    total = sum(n for _, _, _, n in joint)
    require(total > 0)

    def marginal(**fields):
        return sum(
            n for a, b, c, n in joint if fields.items() <= dict(a=a, b=b, c=c).items()
        )

    return sum(
        n
        / total
        * log(
            marginal(a=a, b=b, c=c)
            * marginal(b=b)
            / (marginal(a=a, b=b) * marginal(b=b, c=c))
        )
        for a, b, c, n in joint
        if n
    )


def chain_flow(previous, last, velocities):
    """Linear context extrapolation followed by Euler transport with supplied fields."""
    require(velocities)
    z = [last + i * (last - previous) for i in range(1, len(velocities[0]) + 1)]
    for row in velocities:
        z = [x + v / len(velocities) for x, v in zip(z, row, strict=True)]
    return z


STUDIES = {
    "2606.10820v3": Example(
        forcing,
        (
            [[0.5, 0.5], [0.8, 0.2]],
            [0.5, 0.3],
        ),
        "Noise-conditioned teacher sample construction",
    ),
    "2606.11552v3": Example(
        chain_reward,
        ([0.5, 0.5, 0.5],),
        "Normalized differentiable joint-prefix reward (Eq. 12)",
    ),
    "2608.02438v2": Example(
        xpress,
        (
            [0, 0, 0],
            1,
            [[0, 0]] * 3,
            [[1, 0], [0, 1]],
            2,
        ),
        "Parallel Jacobi refinement from previous-iteration neighbors",
    ),
    "2610.02665v2": Example(
        continuous,
        (
            [3, 4],
            [0, 1],
            0.6,
            5,
        ),
        "Spherical embedding and continuous forward noising",
    ),
    "2610.31439v1": Example(
        stan,
        (
            [(1, 2)],
            [1, 2],
        ),
        "Structural edge and node super-token inputs",
    ),
    "2610.31819v1": Example(
        lenient,
        (
            [0.8, 0.2],
            [0.2, 0.8],
            0.3,
        ),
        "TV-constrained verifier interpolation",
    ),
    "2610.35804v1": Example(
        reveal,
        (
            [0.5, 0.5],
            [[1, 0.5], [0.8, 1]],
        ),
        "Counterfactual reveal ranking by other-position surprisal",
    ),
    "2610.40847v1": Example(
        markov_gap,
        ([(0, 1, 0, 10), (1, 1, 1, 10)],),
        "Missing-history conditional information in a Markov head",
    ),
    "2611.08669v1": Example(
        chain_flow,
        (
            1,
            2,
            [[1, -1], [1, -1]],
        ),
        "Latent extrapolation and Euler transport",
    ),
}
