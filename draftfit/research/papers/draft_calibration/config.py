"""Inputs for the single-position CPU replay."""

from typing import Annotated, Literal

from pydantic import Field

from draftfit.config.schema import StrictConfigModel

Requests = Annotated[
    list[Annotated[str, Field(min_length=1)]], Field(min_length=1, max_length=32)
]


class DraftCalibrationConfig(StrictConfigModel):
    method: Literal["draft_calibration"]
    draft_path: str = Field(min_length=1)
    target_path: str = Field(min_length=1)
    calibration_requests: Requests
    evaluation_requests: Requests
    output_dir: str = Field(min_length=1)

    def execute(self):
        from .method import replay

        return replay(self)
