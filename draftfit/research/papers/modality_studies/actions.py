"""Action decision rules on decoded states. No simulator or device I/O."""

from math import atan2, cos, dist, exp, sin
from statistics import mean


def action_gap(a, b):
    if len(a) != 7 or len(b) != 7:
        raise ValueError("Expected translation, rotation and grip")
    return dist(a[:3], b[:3]) + dist(a[3:6], b[3:6]) + (a[6] != b[6])


def retrieval_gate(history, candidates, similarities):
    """Zora Eqs. 2–9; candidates sorted by retrieval score."""

    def roughness(a, b, c):
        extrapolated = [2 * y - x for x, y in zip(a[:6], b[:6])] + [b[6]]
        return min(1.0, action_gap(c, extrapolated) / 0.5)

    recent = [roughness(*history[j - 2 : j + 1]) for j in range(2, len(history))]
    threshold = min(0.45, max(0.2, 0.5 - mean(recent[-16:])))
    if roughness(*history[-2:], candidates[0]) < threshold:
        return {"via": "kinematic", "index": 0}
    weights = list(map(exp, similarities))
    total = sum(weights)
    center = [
        sum(w * x for w, x in zip(weights, col, strict=True)) / total
        for col in zip(*candidates, strict=True)
    ]
    j = min(range(len(candidates)), key=lambda i: action_gap(candidates[i], center))
    spread = (
        sum(w * action_gap(candidates[j], a) for w, a in zip(weights, candidates))
        / total
    )
    if spread < 0.2:
        return {"via": "consensus", "index": j}
    return {"via": "verify", "index": None}


def zora():
    still = [0.0] * 7
    return retrieval_gate(
        [still] * 3, [[x] + still[1:] for x in (0.9, 0.91, 0.92)], [0.9, 0.8, 0.7]
    )


def error_moment(draft, target):
    """VSpark calibration: uncentered second moment of six-axis substitution errors."""
    errors = [
        [x - y for x, y in zip(a, b, strict=True)]
        for a, b in zip(draft, target, strict=True)
    ]
    if not errors or any(len(e) != 6 for e in errors):
        raise ValueError("Need paired 6D substitutions")
    return [[mean(e[i] * e[j] for e in errors) for j in range(6)] for i in range(6)]


def vspark():
    return {
        "covariance": error_moment(
            [[1, 2, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], [[0] * 6] * 2
        )
    }


def robot_prefix(draft, target, tolerance):
    """TrailBlazer-R: atomic 7D commands; thresholds use decoded units."""
    if len(tolerance) != 6:
        raise ValueError("Need six component thresholds")

    def sign(v):
        return (v > 0) - (v < 0)

    accepted = 0
    for a, b in zip(draft, target):
        if len(a) != 7 or len(b) != 7:
            raise ValueError("Incomplete command")
        if sign(a[6]) != sign(b[6]) or not all(
            abs(x - y) <= t for x, y, t in zip(a, b, tolerance)
        ):
            break
        accepted += 1
    return accepted


def trailblazer_r():
    return {
        "accepted": robot_prefix(
            [[0] * 6 + [1], [0] * 6 + [-1]], [[0.01] * 7] * 2, [0.02] * 6
        )
    }


def trajectory_prefix(draft, target, longitudinal=0.3, lateral=0.5, heading=None):
    """Trailblazer-AD: optional wrapped heading difference, in radians."""
    accepted = 0
    for a, b in zip(draft, target):
        if not (abs(a[0] - b[0]) <= longitudinal and abs(a[1] - b[1]) <= lateral):
            break
        if heading is not None:
            delta = a[2] - b[2]
            if not abs(atan2(sin(delta), cos(delta))) <= heading:
                break
        accepted += 1
    return accepted


def trailblazer_ad():
    return {
        "accepted": trajectory_prefix([[0.3, 0.5], [0.31, 0], [0, 0]], [[0, 0]] * 3)
    }


def sag_window(state, velocity, steps, target, tolerance):
    """SAG-Residual Eq. 6, signed integration intervals and fixed reference."""
    drafts = [list(state)]
    for h in steps:
        drafts.append([x + h * v for x, v in zip(drafts[-1], velocity, strict=True)])
    verified = [target(i, x) for i, x in enumerate(drafts[:-1])]
    for i, (h, true) in enumerate(zip(steps, verified)):
        if abs(h) * dist(true, velocity) > tolerance:
            fixed = [x + h * v for x, v in zip(drafts[i], true)]
            return {"accepted": i, "state": fixed, "corrected": True}
    return {"accepted": len(steps), "state": drafts[-1], "corrected": False}


def sag():
    return sag_window([0.0], [1.0], [0.1] * 3, lambda i, x: [1.0 + i], 0.05)


def noised(draft, noise, sigma):
    return [(1 - sigma) * a + sigma * z for a, z in zip(draft, noise, strict=True)]


def feedback(draft, offset, noise, tau, newer_field, threshold):
    """SAVE-WAM Eqs. 9–11, flattened temporally aligned verification segment."""
    segment = draft[offset : offset + len(noise)]
    if offset < 0 or not noise or len(segment) != len(noise):
        raise ValueError("Segment outside action horizon")
    velocity = newer_field(noised(segment, noise, tau), tau)
    score = mean(
        (v - z + a) ** 2 for v, z, a in zip(velocity, noise, segment, strict=True)
    )
    return {"score": score, "replan": score > threshold}


def save_wam():
    return feedback(
        [5.0, 0.1, 0.2], 1, [0.0, 0.0], 0.5, lambda x, t: [-2 * v for v in x], 0.004
    )


def check_redraw(draft, noise, levels, field, threshold, horizon):
    """SpecWAM: flattened rows, last component of each action is the gripper."""
    low, high = levels
    if not 0 < low < high <= 1 or not 1 <= horizon <= len(draft):
        raise ValueError("Invalid levels or check horizon")
    proposals = []
    for sigma in levels:
        noisy = [noised(a, z, sigma) for a, z in zip(draft, noise, strict=True)]
        proposals.append(
            [
                [x - sigma * v for x, v in zip(row, velocity, strict=True)]
                for row, velocity in zip(noisy, field(noisy, sigma), strict=True)
            ]
        )
    score = max(
        dist(a[:-1], b[:-1]) / (len(a) - 1) ** 0.5
        for a, b in zip(draft[:horizon], proposals[0][:horizon])
    )
    redraw = score > threshold
    return {"score": score, "redraw": redraw, "action": proposals[int(redraw)]}


def specwam():
    return check_redraw(
        [[1.0, 0.0]], [[0.0, 1.0]], [0.1, 0.8], lambda x, s: [[0.0, 0.0]], 0.05, 1
    )
