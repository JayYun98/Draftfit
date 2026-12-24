"""Allocate spare verification rows to request prefixes at a fixed draft depth."""

from heapq import heapify, heappop, heappush
from math import frexp, ldexp
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Probability = Annotated[float, Field(ge=0, le=1, strict=True, allow_inf_nan=False)]
Row = Annotated[list[Probability], Field(min_length=1)]


class PaddingAllocationConfig(StrictConfigModel):
    method: Literal["padding_allocation"]
    target_rows: int = Field(gt=0, strict=True)
    conditional_acceptance: list[Row] = Field(min_length=1)
    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_shape(self):
        rows = self.conditional_acceptance
        if len(rows) > self.target_rows:
            raise ValueError("each request needs an anchor row")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("all requests must use the same draft depth")
        return self

    def execute(self):
        rows = self.conditional_acceptance
        lengths = [0] * len(rows)
        # Each next prefix has no more probability mass than its predecessor.
        # Rank normalized products even below the smallest positive float.
        heap = []
        for i, row in enumerate(rows):
            if row[0] > 0:
                mantissa, exponent = frexp(row[0])
                heap.append((-exponent, -mantissa, i))
        heapify(heap)
        gain = 0.0
        spare = self.target_rows - len(rows)
        while heap and spare:
            neg_exp, neg_mantissa, i = heappop(heap)
            gain += ldexp(-neg_mantissa, -neg_exp)
            lengths[i] += 1
            spare -= 1
            if lengths[i] < len(rows[i]):
                conditional = rows[i][lengths[i]]
                if conditional > 0:
                    m, e = frexp(conditional)
                    next_m, adjust = frexp(-neg_mantissa * m)
                    heappush(heap, (neg_exp - e - adjust, -next_m, i))
        return dict(
            verification_lengths=lengths, unused_rows=spare, expected_accepted=gain
        )
