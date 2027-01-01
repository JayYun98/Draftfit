"""Audit one QuotaAccept node with independent, identically distributed draws."""

from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Count = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
Histogram = Annotated[list[Count], Field(min_length=1, max_length=64)]


def _law(counts):
    total = sum(counts)
    return [Fraction(n, total) for n in counts]


def _thresholds(p, q, draws):
    # Phi(D) is the maximum of D * Q - P over ratio-sorted prefixes.
    # Inverting these lines gives the largest zero even on a flat segment.
    prefixes = []
    target = draft = 0
    for _, a, b in sorted((a / b, a, b) for a, b in zip(p, q) if b):
        target += a
        draft += b
        prefixes.append((target, draft))

    def solve(x):
        tail = [Fraction(0)]
        for _ in range(draws):
            mass = x + tail[-1]
            tail.append(min((mass + a) / b for a, b in prefixes))
        return tail[::-1]

    # Equations 12–13. Keep the feasible endpoint so the fallback
    # correction stays nonnegative even for a non-dyadic root.
    zero = solve(Fraction(0))
    if zero[0] - zero[1] == 1:
        return Fraction(0), zero
    if draws == 1:
        return 1 - sum(map(min, p, q)), [Fraction(1), Fraction(0)]
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(40):
        mid = (lo + hi) / 2
        d = solve(mid)
        gap = d[0] - d[1] - 1
        if not gap:
            return mid, d
        if gap < 0:
            lo = mid
        else:
            hi = mid
    return hi, solve(hi)


class QuotaAcceptConfig(StrictConfigModel):
    method: Literal["quota_accept"]
    output_dir: str = Field(min_length=1)
    target_counts: Histogram
    draft_counts: Histogram
    draws: int = Field(strict=True, ge=1, le=8)

    @model_validator(mode="after")
    def check_counts(self):
        if len(self.target_counts) != len(self.draft_counts):
            raise ValueError("histograms must use the same token indices")
        if not sum(self.target_counts) or not sum(self.draft_counts):
            raise ValueError("each histogram needs positive mass")
        return self

    def execute(self):
        p, q = _law(self.target_counts), _law(self.draft_counts)
        x, d = _thresholds(p, q, self.draws)
        reach = Fraction(1)
        accepted = [Fraction(0)] * len(p)
        rates = []
        for upper, lower in zip(d, d[1:]):
            row = [
                min(1, max(0, (a / b - lower) / (upper - lower))) if b else 0
                for a, b in zip(p, q)
            ]
            mass = [reach * b * rate for b, rate in zip(q, row)]
            accepted = [a + m for a, m in zip(accepted, mass)]
            reach -= sum(mass)
            rates.append(list(map(float, row)))

        # Appendix F.1, Eq. 18: renormalizing the clipped residual alone
        # would bias the output whenever the root bracket has slack.
        slack = d[0] - d[1] - 1
        fallback = (
            p
            if not x
            else [(slack * a + max(0, a - d[0] * b)) / x for a, b in zip(p, q)]
        )
        output = [a + reach * f for a, f in zip(accepted, fallback)]
        if output != p or sum(fallback) != 1 or min(fallback) < 0:
            raise ArithmeticError("QuotaAccept did not reconstruct the target law")
        return {
            "accept_given_token_by_draw": rates,
            "acceptance": float(1 - reach),
            "single_draw_overlap": float(sum(map(min, p, q))),
            "fallback_probability": float(reach),
            "fallback_distribution": list(map(float, fallback)),
            "output_distribution": list(map(float, output)),
        }
