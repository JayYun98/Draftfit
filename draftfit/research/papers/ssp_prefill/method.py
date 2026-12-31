"""Replay SSP verification on aligned K/V and causal attention traces."""

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Scalar = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Weight = Annotated[Scalar, Field(ge=0, le=1)]
Vector = Annotated[list[Scalar], Field(min_length=1)]
Head = Annotated[list[Vector], Field(min_length=1)]
Attention = Annotated[list[list[Weight]], Field(min_length=1)]


class BandLayer(StrictConfigModel):
    native_k: list[Head] = Field(min_length=1)
    native_v: list[Head] = Field(min_length=1)
    draft_k: list[Head] = Field(min_length=1)
    draft_v: list[Head] = Field(min_length=1)
    attention: list[Attention] = Field(min_length=1)


def _errors(native, draft, epsilon):
    # Compute one scale across all prompt positions, including the final token.
    size = len(native) * len(native[0])
    # Match Eq. 9: dividing each element by sqrt(size) first can
    # perturb exact threshold ties. Scale only if the sum overflows.
    try:
        squares = math.fsum(x * x for row in native for x in row)
    except OverflowError:
        squares = math.inf
    if math.isfinite(squares):
        scale = math.sqrt(squares / size + epsilon)
    else:
        scale = math.hypot(
            math.sqrt(epsilon), *(x / math.sqrt(size) for row in native for x in row)
        )
    if not math.isfinite(scale):
        raise ValueError("native RMS out of range")
    return [math.dist(a, b) / scale for a, b in zip(native[:-1], draft[:-1])]


class SSPPrefillConfig(StrictConfigModel):
    method: Literal["ssp_prefill"]
    output_dir: str = Field(min_length=1)
    anchor_depth: int = Field(ge=0, strict=True)
    conservative_depth: int = Field(gt=0, strict=True)
    full_depth: int = Field(gt=0, strict=True)
    threshold: Scalar = Field(ge=0)
    epsilon: Scalar = Field(gt=0)
    band: list[BandLayer] = Field(min_length=1)

    @model_validator(mode="after")
    def check_trace(self):
        if (
            not self.anchor_depth + len(self.band)
            <= self.conservative_depth
            < self.full_depth
        ):
            raise ValueError(
                "require verification depth <= conservative depth < full depth"
            )
        first = self.band[0]
        kv_heads, query_heads = len(first.native_k), len(first.attention)
        n, dim = len(first.native_k[0]), len(first.native_k[0][0])
        window = len(first.attention[0])
        if query_heads % kv_heads or window > n:
            raise ValueError(
                "require equal query groups and a window within the prompt"
            )
        for layer in self.band:
            for tensor in (
                layer.native_k,
                layer.native_v,
                layer.draft_k,
                layer.draft_v,
            ):
                if len(tensor) != kv_heads or any(
                    len(head) != n or any(len(row) != dim for row in head)
                    for head in tensor
                ):
                    raise ValueError(
                        "K/V tensors must share one [head, token, feature] shape"
                    )
            if len(layer.attention) != query_heads:
                raise ValueError("query head count must be constant")
            for head in layer.attention:
                if len(head) != window:
                    raise ValueError("all heads must use the same final query window")
                for visible, row in enumerate(head, n - window + 1):
                    if len(row) != visible or not math.isclose(
                        math.fsum(row), 1, abs_tol=1e-6
                    ):
                        raise ValueError(
                            "attention must sum to one over the visible prefix"
                        )
        return self

    def execute(self):
        n = len(self.band[0].native_k[0])
        scores = [0.0] * (n - 1)
        for layer in self.band:
            group = len(layer.attention) // len(layer.native_k)
            for i, (k, v) in enumerate(zip(layer.native_k, layer.native_v)):
                dk = _errors(k, layer.draft_k[i], self.epsilon)
                dv = _errors(v, layer.draft_v[i], self.epsilon)
                for head in layer.attention[i * group : (i + 1) * group]:
                    for row in head:
                        for j, weight in enumerate(row[: n - 1]):
                            score = len(row) * weight * (dk[j] + dv[j])
                            if not math.isfinite(score):
                                raise ValueError("verification score out of range")
                            scores[j] = max(scores[j], score)
        verified = self.anchor_depth + len(self.band)
        aggressive = [s <= self.threshold for s in scores]
        return dict(
            nonfinal_scores=scores,
            routes=["aggressive" if a else "conservative" for a in aggressive]
            + ["full"],
            exit_depths=[verified if a else self.conservative_depth for a in aggressive]
            + [self.full_depth],
        )
