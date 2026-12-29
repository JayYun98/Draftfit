"""Aggregate offline acceptance signals for one aligned answer."""

from math import fsum, isclose
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class AnswerToken(StrictConfigModel):
    emitted: int = Field(strict=True, ge=0)
    target: list[Probability]
    draft: list[Probability]
    special: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def check_distributions(self):
        if len(self.target) != len(self.draft) or self.emitted >= len(self.target):
            raise ValueError("token and distributions must share a vocabulary")
        for row in (self.target, self.draft):
            total = fsum(row)
            if not isclose(total, 1.0, rel_tol=1e-8):
                raise ValueError("each probability row must sum to one")
        if self.target[self.emitted] == 0:
            raise ValueError("emitted token must have positive target probability")
        return self


def _normalize(row):
    total = fsum(row)
    return row if total == 1 else [x / total for x in row]


def _summary(values):
    ordered = sorted(values)
    lower, tenths = divmod(len(values) - 1, 10)
    p10 = ordered[lower]
    if tenths:
        p10 += (ordered[lower + 1] - p10) * (tenths / 10)
    return {
        "mean": fsum(values) / len(values),
        "minimum": ordered[0],
        "p10": p10,
        "below_half": sum(x < 0.5 for x in values) / len(values),
    }


class AcceptanceFeaturesConfig(StrictConfigModel):
    method: Literal["acceptance_features"]
    tokens: list[AnswerToken]
    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_answer(self):
        if not any(not token.special for token in self.tokens):
            raise ValueError("answer needs at least one non-special token")
        if len({len(token.target) for token in self.tokens}) != 1:
            raise ValueError("vocabulary size must be constant across the answer")
        return self

    def execute(self):
        ratios, overlaps, agreements = [], [], []
        for token in self.tokens:
            if token.special:
                continue
            p, q, y = _normalize(token.target), _normalize(token.draft), token.emitted
            # Capping before division also handles zero draft support.
            ratios.append(1.0 if p[y] >= q[y] else p[y] / q[y])
            overlaps.append(1.0 if p == q else min(1.0, fsum(map(min, p, q))))
            agreements.append(int(q.index(max(q)) == y))
        return {
            "scored_tokens": len(ratios),
            "realized_ratio": _summary(ratios),
            "expected_acceptance": _summary(overlaps),
            "greedy_agreement": _summary(agreements),
        }
