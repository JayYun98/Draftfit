"""Replay tree choices from recorded MoE routing at one operating point."""

from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Positive = Annotated[int, Field(gt=0, strict=True)]
Expert = Annotated[int, Field(ge=0, strict=True)]
Route = Annotated[list[Expert], Field(min_length=1)]
Layer = Annotated[list[Route], Field(min_length=1)]
Nonnegative = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]


class Candidate(StrictConfigModel):
    depth: Positive
    width: Positive
    mean_accepted: Nonnegative
    layers: list[Layer] = Field(min_length=1)


class ExpertFootprintConfig(StrictConfigModel):
    method: Literal["expert_footprint"]
    output_dir: str = Field(min_length=1)
    experts_per_layer: Positive
    base_ms: float = Field(gt=0, strict=True, allow_inf_nan=False)
    depth_ms: Nonnegative
    width_ms: Nonnegative
    expert_ms: Nonnegative
    candidates: list[Candidate] = Field(min_length=1)

    @model_validator(mode="after")
    def check_routes(self):
        shapes = set()
        first = self.candidates[0].layers
        top_k = len(first[0][0])
        for item in self.candidates:
            shape = item.depth, item.width
            if shape in shapes:
                raise ValueError("provide one batch per distinct tree shape")
            shapes.add(shape)
            if len(item.layers) != len(first):
                raise ValueError("use the same MoE layers across shapes")
            for layer in item.layers:
                if len(layer) != len(item.layers[0]):
                    raise ValueError("layers must describe the same token batch")
                for route in layer:
                    if len(route) != top_k or len(set(route)) != top_k:
                        raise ValueError(
                            "each token needs the same number of distinct experts"
                        )
                    if max(route) >= self.experts_per_layer:
                        raise ValueError("expert index outside layer")
        return self

    def execute(self):
        rows = []
        scores = []
        for item in self.candidates:
            counts = [
                len({e for route in layer for e in route}) for layer in item.layers
            ]
            footprint = Fraction(sum(counts), len(counts))
            # Compare exact ratios of the decimal inputs, including tied scores.
            shape_cost = (
                Fraction(str(self.base_ms))
                + Fraction(str(self.depth_ms)) * item.depth
                + Fraction(str(self.width_ms)) * item.width
            )
            full_cost = shape_cost + Fraction(str(self.expert_ms)) * footprint
            accepted = Fraction(str(item.mean_accepted))
            scores.append((accepted / shape_cost, accepted / full_cost))
            try:
                rows.append(
                    dict(
                        depth=item.depth,
                        width=item.width,
                        routed_tokens=len(item.layers[0]),
                        distinct_per_layer=counts,
                        mean_distinct=float(footprint),
                        shape_only_ms=float(shape_cost),
                        modeled_ms=float(full_cost),
                    )
                )
            except OverflowError as exc:
                raise ValueError("modeled cost exceeds the output range") from exc

        def winner(column):
            index = max(range(len(rows)), key=lambda i: scores[i][column])
            return dict(depth=rows[index]["depth"], width=rows[index]["width"])

        return dict(candidates=rows, shape_only=winner(0), with_footprint=winner(1))
