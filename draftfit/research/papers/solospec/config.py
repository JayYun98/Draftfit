"""Configuration for the local Qwen3 SoloSpec experiment."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Prompts = Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]


class SoloSpecConfig(StrictConfigModel):
    method: Literal["solospec_greedy"]
    model_path: str = Field(min_length=1)
    adapter_path: str | None = None
    train_prompts: Prompts
    eval_prompts: Prompts
    steps: int = Field(default=100, ge=0)
    width: int = Field(default=4, ge=2, le=32)
    rank: int = Field(default=8, ge=1, le=128)
    last_layers: int = Field(default=4, ge=1)
    max_new_tokens: int = Field(default=8, ge=1, le=128)
    seed: int = 317
    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def separate_prompts(self):
        if set(self.train_prompts) & set(self.eval_prompts):
            raise ValueError("training and evaluation prompts must be disjoint")
        return self
