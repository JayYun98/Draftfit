"""Rank entire MoE layers by the number of distinct experts used per pass."""

from typing import Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel
from draftfit.research.papers.expert_footprint.method import Layer, Positive


class VerificationPass(StrictConfigModel):
    prompt_id: str = Field(min_length=1)
    layers: list[Layer] = Field(min_length=1)


def _totals(passes):
    # Reset the union for every pass, including repeated passes on one prompt.
    return [
        sum(len({e for route in layer for e in route}) for layer in column)
        for column in zip(*(item.layers for item in passes))
    ]


class ExpertPlacementConfig(StrictConfigModel):
    method: Literal["expert_placement"]
    output_dir: str = Field(min_length=1)
    experts_per_layer: Positive
    offload_layers: int = Field(strict=True, ge=0)
    profile: list[VerificationPass] = Field(min_length=1)
    evaluation: list[VerificationPass] = Field(min_length=1)

    @model_validator(mode="after")
    def check_layout(self):
        first = self.profile[0].layers
        if self.offload_layers > len(first):
            raise ValueError("budget exceeds the number of routed layers")
        profile_ids = {p.prompt_id for p in self.profile}
        if any(p.prompt_id in profile_ids for p in self.evaluation):
            raise ValueError("profile and evaluation must use disjoint prompt IDs")
        width, top_k = len(first[0]), len(first[0][0])
        for item in self.profile + self.evaluation:
            if len(item.layers) != len(first):
                raise ValueError("expected the same routed layers in every pass")
            for layer in item.layers:
                if len(layer) != width:
                    raise ValueError("keep the verification width fixed")
                for route in layer:
                    if len(route) != top_k or len(set(route)) != top_k:
                        raise ValueError(
                            "use a fixed number of distinct experts per token"
                        )
                    if max(route) >= self.experts_per_layer:
                        raise ValueError("expert ID outside the layer")
        return self

    def execute(self):
        profile = _totals(self.profile)
        layers = range(len(profile))
        k = self.offload_layers
        # All layers share a pass count. Stable integer sorting preserves ties.
        selected = sorted(layers, key=profile.__getitem__)[:k]
        evaluation = _totals(self.evaluation)

        def report(indices):
            per_pass = sum(evaluation[i] for i in indices) / len(self.evaluation)
            return {
                "offloaded_layers": list(indices),
                "mean_experts_per_pass": per_pass,
                "mean_experts_per_offloaded_layer": per_pass / k if k else None,
            }

        return {
            "profile_means": [x / len(self.profile) for x in profile],
            "evaluation_means": [x / len(self.evaluation) for x in evaluation],
            "smallest_union": report(selected),
            "first": report(layers[:k]),
            "last": report(layers[len(profile) - k :]),
        }
