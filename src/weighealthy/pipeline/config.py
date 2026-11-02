"""Pipeline configuration, loaded from the YAML files in configs/."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ViewsConfig(_Section):
    top_down: bool = True
    side_count: int = 0


class RecognizerConfig(_Section):
    model: str = "Qwen/Qwen3.5-4B"
    max_views: int = 4


class SegmenterConfig(_Section):
    model: str = "facebook/sam3"
    threshold: float = 0.5


class ReconstructorConfig(_Section):
    name: str = "vggt"
    model: str = "facebook/VGGT-1B"


class ScaleConfig(_Section):
    anchor: Literal["rig", "card", "metric"]
    side_radius_m: float | None = None
    border_depth_m: float | None = None
    metric_correction: float = 1.0


class EstimationConfig(_Section):
    cell_size_m: float = 0.002


class PipelineConfig(_Section):
    name: str
    views: ViewsConfig = ViewsConfig()
    recognizer: RecognizerConfig = RecognizerConfig()
    segmenter: SegmenterConfig = SegmenterConfig()
    reconstructor: ReconstructorConfig = ReconstructorConfig()
    scale: ScaleConfig
    estimation: EstimationConfig = EstimationConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
