"""Run the recognition, segmentation, reconstruction and estimation stages on a Dish."""

from __future__ import annotations

from weighealthy.pipeline.config import PipelineConfig
from weighealthy.pipeline.pipeline import DishEstimator, Pipeline, PipelineResult

__all__ = ["DishEstimator", "Pipeline", "PipelineConfig", "PipelineResult"]
