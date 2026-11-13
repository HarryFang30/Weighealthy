"""Pipeline configuration, loaded from the YAML files in configs/.

Environment variables such as ${WEIGHEALTHY_MODELS} expand when a file loads.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from weighealthy.domain import ViewSetSpec
from weighealthy.estimation.food_table import DensitySource
from weighealthy.estimation.points import CONFIDENCE_QUANTILE
from weighealthy.estimation.volume import CELL_SIZE_M
from weighealthy.segmentation.base import SplitRule


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ViewsConfig(_Section):
    top_down: bool = True
    side_count: int = 0

    def spec(self) -> ViewSetSpec:
        return ViewSetSpec(self.top_down, self.side_count)


class RecognizerConfig(_Section):
    model: str = "Qwen/Qwen3.5-4B"
    max_views: int = 4


class DirectConfig(_Section):
    """Ask the recognizer's model for a Direct Estimate from up to max_views Views."""

    max_views: int = 1


class SegmenterConfig(_Section):
    model: str = "facebook/sam3"
    threshold: float = 0.5
    # "softnorm" splits the food region by each name's scaled evidence; see docs/adr/0014.
    split: SplitRule = "text"

    def cache_key(self) -> str:
        """The stage-cache key; the default split leaves keys from before the option unchanged."""
        return self.model_dump_json(exclude={"split"} if self.split == "text" else None)


class ReconstructorConfig(_Section):
    name: str = "vggt"
    model: str = "facebook/VGGT-1B"
    # Stretch each Reconstruction to a View's known focal length; see docs/adr/0011.
    known_focal_length: bool = False


class ScaleConfig(_Section):
    anchor: Literal["rig", "card", "metric", "camera_height"]
    meters_per_unit: float | None = None
    metric_correction: float = 1.0
    fallback_metric: bool = False
    camera_height_m: float | None = None


class EstimationConfig(_Section):
    cell_size_m: float = CELL_SIZE_M
    confidence_quantile: float = CONFIDENCE_QUANTILE
    # Literature Density, or Effective Density fitted on the depth sensor's Food Volumes, which a
    # setup measuring true volume can use as it is; see weighealthy.estimation.food_table.
    densities: DensitySource = "literature"


class PipelineConfig(_Section):
    name: str
    views: ViewsConfig = ViewsConfig()
    recognizer: RecognizerConfig = RecognizerConfig()
    direct: DirectConfig | None = None
    segmenter: SegmenterConfig = SegmenterConfig()
    reconstructor: ReconstructorConfig = ReconstructorConfig()
    scale: ScaleConfig
    estimation: EstimationConfig = EstimationConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        return cls.model_validate(yaml.safe_load(os.path.expandvars(Path(path).read_text())))
