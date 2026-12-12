"""Small serving decisions and event replays."""

from math import log, sqrt

from .core import Example, distribution, ranked, require


def pipe_lilt(profiles, ttft, tpot, free):
    """Rows: chunk, horizon, effective tokens, time, first latency, token latency, KV."""
    options = [
        row
        for row in profiles
        if row[4] <= ttft and row[5] <= tpot and row[6] <= free and row[3] > 0
    ]
    return list(max(options, key=lambda x: x[2] / x[3])[:2]) if options else None


def papa(taps, starts, durations):
    """Earliest feature-ready start for each draft stage including predecessor waits."""
    clock = 0
    schedule = []
    for layer, start, duration in zip(taps, starts, durations, strict=True):
        require(start >= 0 and duration > 0)
        clock = max(start, clock)
        schedule.append([layer, clock, clock + duration])
        clock += duration
    return schedule


def js2(active, return_times, horizon, threshold):
    require(min(active, horizon, threshold) >= 0)
    load = active + sum(0 <= t <= horizon for t in return_times)
    return [load, load <= threshold]


def split_verify(tokens, cpu, stream):
    ac, bc = cpu
    ast, bst = stream
    require(tokens >= 0 and min(ac, ast) > 0)
    return min(
        range(tokens + 1), key=lambda x: max(ac * x + bc, ast * (tokens - x) + bst)
    )


def cadence(ar, slack, epsilon, rho, plans):
    require(ar > 0 and slack and 0 <= rho <= 1)
    limit = (1 + epsilon) * ar + min(slack) * (rho if min(slack) >= 0 else 1)
    feasible = [
        (gain / time, i) for i, (time, gain) in enumerate(plans) if 0 < time <= limit
    ]
    return max(feasible)[1] if feasible else None


def dstreamer(tokens, target, k, gamma):
    require(k >= 1 and 0 <= gamma <= 1)
    alive = True
    hard = soft = 0
    for i, (token, p) in enumerate(zip(tokens, target, strict=True)):
        require(0 <= token < len(distribution(p)) and p[token] > 0)
        alive &= token in ranked(p)[:k]
        hard += gamma**i * alive
        soft += log(p[token])
    return [hard, soft]


def between_requests(params, grads, m, v, step, rate, decay):
    """Fused scalar AdamW update for unfrozen draft coordinates."""
    require(step > 0 and rate > 0)
    output = []
    for x, g, a, b in zip(params, grads, m, v, strict=True):
        if g is None:
            output.append([x, a, b])
            continue
        a = 0.9 * a + 0.1 * g
        b = 0.999 * b + 0.001 * g * g
        update = a / (1 - 0.9**step) / (sqrt(b / (1 - 0.999**step)) + 1e-8)
        output.append([x * (1 - rate * decay) - rate * update, a, b])
    return output


def closed_loop(sessions, step_cost):
    """A session lists think times before each of its one-step requests."""
    require(
        step_cost
        and min(step_cost) > 0
        and all(t >= 0 for row in sessions for t in row)
    )
    pending = [(row[0], i, 0) for i, row in enumerate(sessions) if row]
    clock = 0
    log = []
    while pending:
        clock = max(clock, min(pending)[0])
        batch = sorted(x for x in pending if x[0] <= clock)[: len(step_cost)]
        clock += step_cost[len(batch) - 1]
        log.append([clock, [x[1] for x in batch]])
        for item in batch:
            pending.remove(item)
            _, i, t = item
            if t + 1 < len(sessions[i]):
                pending.append((clock + sessions[i][t + 1], i, t + 1))
    return log


STUDIES = {
    "2611.36722v2": Example(
        pipe_lilt,
        (
            [(2, 2, 4, 1, 1, 2, 5), (1, 1, 2, 1, 1, 1, 1)],
            2,
            2,
            3,
        ),
        "Joint chunk and horizon filter under latency and KV limits",
    ),
    "2611.37439v1": Example(
        papa,
        (
            [8, 3, 1],
            [0, 3, 1],
            [2, 1, 1],
        ),
        "Layer tap availability and overlapped draft-stage timing",
    ),
    "2611.38629v2": Example(
        js2,
        (
            4,
            [1, 3, 5],
            3,
            5,
        ),
        "Tool-return-aware graph selection",
    ),
    "2611.39543v1": Example(
        split_verify,
        (
            12,
            (2, 0),
            (1, 0),
        ),
        "Integer CPU/stream minimax split on affine costs",
    ),
    "2612.04294v1": Example(
        cadence,
        (
            10,
            [2, 5],
            0.1,
            0.5,
            [(10, 1), (12, 2), (13, 4)],
        ),
        "Least-slack slowdown cap and feasible plan selection",
    ),
    "2612.04814v1": Example(
        dstreamer,
        (
            [0, 1, 0],
            [[0.75, 0.25]] * 3,
            1,
            0.9,
        ),
        "Discounted top-k prefix reward and soft trajectory score",
    ),
    "2612.13627v1": Example(
        between_requests,
        (
            [1, 2],
            [1, None],
            [0, 0],
            [0, 0],
            1,
            0.1,
            0.1,
        ),
        "Between-request AdamW reference with frozen target coordinates",
    ),
    "2612.15798v1": Example(
        closed_loop,
        (
            [[0, 0], [1]],
            [2, 3],
        ),
        "Closed-loop re-batching from simulated completions and think times",
    ),
}
