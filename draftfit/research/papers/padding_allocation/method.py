"""Allocate spare verification rows to request prefixes at a fixed draft depth."""

from fractions import Fraction
from heapq import heapify, heappop, heappush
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
        # Keep binary input probabilities exact until the final JSON estimate.
        heap = [(-Fraction(row[0]), i) for i, row in enumerate(rows) if row[0] > 0]
        heapify(heap)
        gain = Fraction(0)
        spare = self.target_rows - len(rows)
        while heap and spare:
            neg_mass, i = heappop(heap)
            gain -= neg_mass
            lengths[i] += 1
            spare -= 1
            if lengths[i] < len(rows[i]):
                conditional = rows[i][lengths[i]]
                if conditional > 0:
                    heappush(heap, (neg_mass * Fraction(conditional), i))
        return dict(
            verification_lengths=lengths,
            unused_rows=spare,
            expected_accepted=float(gain),
        )
