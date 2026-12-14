from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import inf
from operator import itemgetter
from random import Random

__all__ = ["QuotaError", "choose_events"]


class QuotaError(ValueError):
    def __init__(self, message: str, report: dict) -> None:
        super().__init__(message)
        self.report = report


def _is_long_prefix(event: dict) -> bool:
    return event["prefix_tokens"] >= 4096 and event["length_bucket"] in (
        "4k_8k",
        "8k_12k",
    )


def _counts(events):
    domains, pool_domains, domain_lengths, long_prefixes = (Counter() for _ in range(4))
    for event in events:
        domain = event["primary_domain"]
        domains[domain] += 1
        pool_domains[event["pool"], domain] += 1
        domain_lengths[domain, event["length_bucket"]] += 1
        if _is_long_prefix(event):
            long_prefixes[domain] += 1
    return domains, pool_domains, domain_lengths, long_prefixes


def _report_counts(observed, include=()):
    counts = {}
    for key in sorted(observed.keys() | include):
        count = observed.get(key, 0)
        if isinstance(key, tuple):
            outer, inner = key
            counts.setdefault(outer, {})[inner] = count
        else:
            counts[key] = count
    return counts


def choose_events(
    events: Iterable[dict],
    *,
    domain_counts: Mapping[str, int],
    pool_domain_counts: Mapping[tuple[str, str], int] | None = None,
    domain_length_counts: Mapping[tuple[str, str], int] | None = None,
    max_events_per_group: int,
    min_long_prefix: Mapping[str, int] | None = None,
    seed: int,
    time_limit: float = 120.0,
) -> list[dict]:
    """Select events that meet all exact quotas, prefix minima, and the group cap.

    Joint keys are (pool, domain) and (domain, length_bucket). None disables a
    joint quota. Missing cells in a supplied map have zero demand.
    QuotaError reports the solver status and raw availability for cells that
    were observed or explicitly requested, including cells with zero demand.
    """
    exact_quotas = (domain_counts, pool_domain_counts, domain_length_counts)
    min_long_prefix = min_long_prefix or {}

    def matches(selected):
        *exact_counts, long_prefixes = _counts(selected)
        group_counts = Counter(event["group_id"] for event in selected)
        prefix_counts = Counter(
            event["prefix_digest"] for event in selected if "prefix_digest" in event
        )
        return (
            all(
                demand is None or actual == Counter(demand)
                for actual, demand in zip(exact_counts, exact_quotas, strict=True)
            )
            and all(long_prefixes[domain] >= n for domain, n in min_long_prefix.items())
            and max(group_counts.values(), default=0) <= max_events_per_group
            and max(prefix_counts.values(), default=0) <= 1
        )

    if matches([]):
        return []

    ordered = sorted(events, key=itemgetter("id"))
    eligible = []
    for event in ordered:
        domain = event["primary_domain"]
        if domain_counts.get(domain, 0) <= 0:
            continue
        if pool_domain_counts is not None and not pool_domain_counts.get(
            (event["pool"], domain), 0
        ):
            continue
        if domain_length_counts is not None and not domain_length_counts.get(
            (domain, event["length_bucket"]), 0
        ):
            continue
        eligible.append(event)
    Random(seed).shuffle(eligible)

    def failure(message, result=None):
        domains, pool_domains, domain_lengths, long_prefixes = _counts(ordered)
        return QuotaError(
            message,
            {
                "message": message,
                "solver_status": None if result is None else int(result.status),
                "solver_message": None if result is None else str(result.message),
                "candidate_events": len(ordered),
                "eligible_events": len(eligible),
                "max_events_per_group": max_events_per_group,
                "requested": {
                    "domain_counts": dict(domain_counts),
                    "pool_domain_counts": (
                        None
                        if pool_domain_counts is None
                        else _report_counts(pool_domain_counts)
                    ),
                    "domain_length_counts": (
                        None
                        if domain_length_counts is None
                        else _report_counts(domain_length_counts)
                    ),
                    "min_long_prefix": dict(min_long_prefix),
                },
                "availability": {
                    "domain_counts": _report_counts(domains, domain_counts),
                    "pool_domain_counts": _report_counts(
                        pool_domains, pool_domain_counts or {}
                    ),
                    "domain_length_counts": _report_counts(
                        domain_lengths, domain_length_counts or {}
                    ),
                    "long_prefix_counts": _report_counts(
                        long_prefixes,
                        domains.keys() | domain_counts.keys() | min_long_prefix.keys(),
                    ),
                },
            },
        )

    try:
        from numpy import zeros
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise failure("Quota selection requires scipy.optimize.milp.") from exc

    lower_bounds, upper_bounds = [], []

    def add_rows(counts, *, lower=None, upper=None):
        indices = {}
        for key, count in sorted(counts.items()):
            indices[key] = len(lower_bounds)
            lower_bounds.append(count if lower is None else lower)
            upper_bounds.append(count if upper is None else upper)
        return indices

    domain_rows = add_rows(domain_counts)
    pool_domain_rows = add_rows(pool_domain_counts or {})
    domain_length_rows = add_rows(domain_length_counts or {})
    prefix_rows = add_rows({d: n for d, n in min_long_prefix.items() if n}, upper=inf)
    group_sizes = Counter(map(itemgetter("group_id"), eligible))
    group_rows = add_rows(
        {
            group: max_events_per_group
            for group, size in group_sizes.items()
            if size > max_events_per_group
        },
        lower=0,
    )
    prefix_sizes = Counter(
        event["prefix_digest"] for event in eligible if "prefix_digest" in event
    )
    duplicate_rows = add_rows(
        {key: 1 for key, size in prefix_sizes.items() if size > 1}, lower=0
    )

    columns = defaultdict(list)
    for event in eligible:
        domain = event["primary_domain"]
        group = event["group_id"]
        rows = [domain_rows[domain]]
        if pool_domain_rows:
            rows.append(pool_domain_rows[event["pool"], domain])
        if domain_length_rows:
            rows.append(domain_length_rows[domain, event["length_bucket"]])
        if domain in prefix_rows and _is_long_prefix(event):
            rows.append(prefix_rows[domain])
        if group in group_rows:
            rows.append(group_rows[group])
        if event.get("prefix_digest") in duplicate_rows:
            rows.append(duplicate_rows[event["prefix_digest"]])
        columns[tuple(rows)].append(event)

    column_events = list(columns.values()) or [[]]
    row_indices = [row for rows in columns for row in rows]
    column_indices = [col for col, rows in enumerate(columns) for _ in rows]
    matrix = coo_matrix(
        ([1.0] * len(row_indices), (row_indices, column_indices)),
        shape=(len(lower_bounds), len(column_events)),
    ).tocsc()
    result = milp(
        zeros(len(column_events)),
        integrality=1,
        bounds=Bounds(0, [len(options) for options in column_events]),
        constraints=LinearConstraint(matrix, lower_bounds, upper_bounds),
        options={"time_limit": time_limit},
    )
    if result.status in (0, 1) and result.x is not None:
        selected = [
            event
            for options, count in zip(column_events, result.x, strict=True)
            for event in options[: round(count)]
        ]
        if matches(selected):
            return selected
        raise failure("Solver output did not satisfy the exact quotas.", result)
    if result.status == 2:
        raise failure("The quotas are infeasible.", result)
    raise failure("The solver did not return a feasible quota selection.", result)
