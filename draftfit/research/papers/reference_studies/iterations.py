"""State-level verification and intermediate loop decisions."""

from math import exp, log, sqrt

from .copying import phrase_tree
from .core import Example, distribution, normalize, ranked, require
from .pipeline import verified


def spot(draft_states, target_states):
    """Shared-noise verifier on resulting mask states, independent of reveal order."""
    for i, (a, b) in enumerate(zip(draft_states, target_states, strict=True)):
        if a != b:
            return [i, b]
    return [len(target_states), target_states[-1]]


def packed(current, target, next_block):
    emitted = verified(current, target)
    require(len(next_block) >= len(emitted))
    return [emitted, next_block[len(emitted) :]]


def ctmc(time, masked, energy, stale, fresh, mark, u):
    """One event with flattened position-token marks. Return conditional mark law."""
    require(time > 0 and masked > 0 and energy >= 0 and 0 <= u < 1)
    require(
        len(distribution(stale)) == len(distribution(fresh))
        and 0 <= mark < len(stale)
        and stale[mark] > 0
    )
    accepted = u * stale[mark] < fresh[mark]
    law = (
        [int(i == mark) for i in range(len(stale))]
        if accepted
        else normalize([max(0, x - y) for x, y in zip(fresh, stale)])
    )
    return [time * exp(-energy / masked), law, accepted]


def guide(lines, first_error, mask):
    if first_error is None:
        return lines
    require(0 <= first_error < len(lines))
    return lines[:first_error] + [[mask] * len(row) for row in lines[first_error:]]


def uploop(shallow, deep, threshold):
    proposed = []
    for row in shallow:
        if max(distribution(row)) < threshold:
            break
        proposed.append(ranked(row)[0])
    return verified(proposed, deep[: len(proposed) + 1])


def packloop(fixed, arrival, holding):
    require(min(fixed, arrival, holding) > 0)
    return sqrt(2 * fixed * arrival / holding)


def skim(pending, checks):
    """Readouts are (depth, offset, token); deeper checks have priority."""
    for _, i, t in sorted(checks, key=lambda x: (-x[0], x[1])):
        require(0 <= i < len(pending))
        if pending[i] != t:
            return [pending[:i] + [t], i]
    return [pending, None]


def loop_cache(pending, logits, margin, step, depth):
    require(depth > 0 and margin >= 0)
    for i, (token, row) in enumerate(zip(pending, logits, strict=True)):
        new = ranked(row)[0]
        if row[new] - row[token] > margin:
            return [step % depth, pending[:i] + [new]]
    return [step % depth, pending]


def fill(copies, readouts, width):
    """Deduplicate coincident paths when admitting copy and shallow candidates."""
    return phrase_tree([*copies, *readouts], width)


def pause(paths, readout):
    """Partition speculative branches, retaining paused states until full verification."""
    flags = [path[: len(readout)] == readout for path in paths]
    return [[i for i, x in enumerate(flags) if x == flag] for flag in (True, False)]


def loop_d(p, q, label, kl, ce):
    require(len(distribution(p)) == len(distribution(q)) and min(q) > 0)
    return sum(
        abs(x - y) + (kl * x * log(x / y) if x else 0) for x, y in zip(p, q)
    ) - ce * log(q[label])


def loop_max(p, q, label, weight):
    require(0 <= weight <= 1 and len(distribution(p)) == len(distribution(q)))
    return (1 - weight) * sum(abs(x - y) for x, y in zip(p, q)) - weight * log(q[label])


def tile_check(tile, required, intermediate):
    require(tile > 0 and required > 0)
    return intermediate[: (-required) % tile]


STUDIES = {
    "2610.22543v2": Example(
        spot,
        (
            [[1, -1], [1, 0]],
            [[1, -1], [1, 1]],
        ),
        "State equality under paired reveal randomness",
    ),
    "2610.33379v1": Example(
        packed,
        (
            [1, 2],
            [1, 3, 4],
            [5, 6, 7, 8],
        ),
        "One-call-ahead continuation suffix reuse",
    ),
    "2611.08362v1": Example(
        ctmc,
        (
            1,
            2,
            2,
            [0.75, 0.25],
            [0.25, 0.75],
            0,
            0.9,
        ),
        "Absorbing-mask event time and joint mark rejection",
    ),
    "2612.16051v1": Example(
        guide,
        (
            [[1, 2], [3], [4, 5]],
            1,
            -1,
        ),
        "Suffix remasking from a supplied first-error judgment",
    ),
    "2610.25004v2": Example(
        uploop,
        (
            [[0.9, 0.1], [0.5, 0.5]],
            [0, 1, 0],
            0.7,
        ),
        "Confidence-limited shallow draft and full-depth correction",
    ),
    "2611.30205v1": Example(
        packloop,
        (
            4,
            2,
            1,
        ),
        "EOQ deep-loop packing optimum",
    ),
    "2611.19896v1": Example(
        skim,
        (
            [1, 2, 3],
            [(1, 0, 2), (3, 1, 4)],
        ),
        "Deepest-first intermediate replacement and suffix discard",
    ),
    "2611.24301v1": Example(
        loop_cache,
        (
            [0, 1],
            [[0, 1], [1, 0]],
            0.5,
            5,
            4,
        ),
        "Cyclic speculative cache plane and margin replacement",
    ),
    "2611.19649v1": Example(
        fill,
        (
            [[1, 2], [1, 3]],
            [[1, 2], [2]],
            5,
        ),
        "Copy and shallow candidate union with shared prefixes",
    ),
    "2610.21594v2": Example(
        pause,
        (
            [[1, 2], [1, 3], [2]],
            [1],
        ),
        "Retain conflicting lookahead branches as paused states",
    ),
    "2612.03418v1": Example(
        loop_d,
        (
            [1, 0],
            [0.5, 0.5],
            0,
            1,
            0.5,
        ),
        "L1, teacher KL and hard-token diffusion loss",
    ),
    "2612.11533v1": Example(
        loop_max,
        (
            [1, 0],
            [0.5, 0.5],
            0,
            0.5,
        ),
        "Mixed token CE and L1 loop objective",
    ),
    "2612.05572v1": Example(
        tile_check,
        (
            8,
            6,
            [3, 4, 5],
        ),
        "Intermediate readout admission into spare projection tile rows",
    ),
}
