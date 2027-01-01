"""Trace analyses with explicit denominators and aligned controls."""

from statistics import mean

from .core import Example, distribution, ranked, require


def multilingual(groups):
    """One (TV, expected single-step acceptance) pair per language."""
    out = []
    for rows in groups:
        tv = mean(
            0.5
            * sum(
                abs(x - y)
                for x, y in zip(distribution(p), distribution(q), strict=True)
            )
            for p, q in rows
        )
        out.append([tv, 1 - tv])
    return out


def ceiling(accepted, block):
    require(block >= 2 and accepted and all(0 <= k < block for k in accepted))
    return [mean(accepted) + 1, accepted.count(block - 1) / len(accepted)]


def break_even(base, candidate):
    """Each arm: committed per round, draft time, verify time, other time."""
    require(
        all(a[0] > 0 and min(a[1:]) >= 0 and sum(a[1:]) > 0 for a in (base, candidate))
    )
    growth = candidate[0] / base[0]
    cost = sum(candidate[1:]) / sum(base[1:])
    return [growth, cost, growth / cost]


def energy(power_trace, committed, deadline):
    """Integrate watts at timestamped endpoints; only useful output enters the divisor."""
    require(len(power_trace) > 1 and committed > 0)
    joules = 0
    for (a, x), (b, y) in zip(power_trace, power_trace[1:]):
        require(a < b and min(x, y) >= 0)
        joules += (b - a) * (x + y) / 2
    return [joules / committed, power_trace[-1][0] - power_trace[0][0] <= deadline]


def runway(cells, ttft, itl):
    """Rows: ID, TTFT, ITL, tokens/s, cost/hour. Compare matched cells only."""
    feasible = [
        (hourly / (3600 * tps), name)
        for name, t, i, tps, hourly in cells
        if t <= ttft and i <= itl and tps > 0
    ]
    return min(feasible)[1] if feasible else None


def bolt(rows):
    """Within-target paired DFlash on/off effect for each reasoning mode."""
    out = []
    for target, baseline, target_on, enabled in rows:
        require(
            target == target_on and min(baseline, enabled) > 0,
            "unmatched Bolt comparison",
        )
        out.append(enabled / baseline)
    return out


def flips(baseline, other):
    """Count text, answer and directional grade changes on the same prompts."""
    pairs = list(zip(baseline, other, strict=True))
    return [
        sum(x[0] != y[0] for x, y in pairs),
        sum(x[1] != y[1] for x, y in pairs),
        sum(bool(x[2] and not y[2]) for x, y in pairs),
        sum(bool(y[2] and not x[2]) for x, y in pairs),
    ]


def fafnir(narrow, wide_clean, wide_history):
    """Controlled argmax comparisons using a fixed teacher-forced continuation."""
    rows = [
        [ranked(z)[0] for z in group]
        for group in zip(narrow, wide_clean, wide_history, strict=True)
    ]
    return [sum(row[i] != row[j] for row in rows) for i, j in ((0, 1), (1, 2), (0, 2))]


def badc(prefix, branches):
    """Audit (ancestors, observed processor input, observed prior call count)."""
    return [
        i
        for i, (path, seen, count) in enumerate(branches)
        if seen != prefix + path or count != len(path)
    ]


STUDIES = {
    "2605.30580v3": Example(
        multilingual,
        ([[([1, 0], [0.25, 0.75])], [([0.5, 0.5], [0.5, 0.5])]],),
        "Per-language TV and acceptance decomposition",
    ),
    "2608.30427v2": Example(
        ceiling,
        (
            [0, 1, 3, 3],
            4,
        ),
        "Anchor-aware acceptance ceiling mass",
    ),
    "2610.24993v3": Example(
        break_even,
        (
            [2, 1, 2, 1],
            [3, 4, 3, 1],
        ),
        "Acceptance gain versus full-step cost growth",
    ),
    "2610.40287v1": Example(
        energy,
        (
            [(0, 10), (1, 20), (3, 10)],
            5,
            2,
        ),
        "Integrated energy per committed token and deadline",
    ),
    "2611.12737v2": Example(
        runway,
        (
            [("a", 2, 1, 20, 3), ("b", 1, 1, 10, 4)],
            1,
            1,
        ),
        "SLA-filtered cost per output token",
    ),
    "2611.20771v1": Example(
        bolt,
        ([("bolt", 10, "bolt", 15), ("bolt", 8, "bolt", 10)],),
        "Within-target reasoning-mode DFlash contrasts",
    ),
    "2611.29663v2": Example(
        flips,
        (
            [("a", 1, 1), ("b", 2, 0)],
            [("b", 2, 0), ("a", 1, 1)],
        ),
        "Paired text, answer and directional correctness changes",
    ),
    "2611.27554v1": Example(
        fafnir,
        (
            [[1, 0], [1, 0]],
            [[0, 1], [1, 0]],
            [[1, 0], [0, 1]],
        ),
        "Teacher-forced width and cache-history disagreement",
    ),
    "2611.04042v1": Example(
        badc,
        (
            [4],
            [([], [4, 0], 0), ([1], [4, 1], 1), ([2], [4, 2], 3)],
        ),
        "Branch-aware processor prefix and call-state conformance",
    ),
}
