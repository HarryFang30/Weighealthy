"""Assemble a Pipeline from its configuration. Models load only here."""

from __future__ import annotations

from pathlib import Path

from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline.cache import NoCache, StageCache
from weighealthy.pipeline.config import PipelineConfig, ScaleConfig
from weighealthy.pipeline.pipeline import Pipeline
from weighealthy.scale import CardAnchor, FallbackAnchor, ModelMetricAnchor, RigAnchor, ScaleAnchor


def build_anchor(config: ScaleConfig) -> ScaleAnchor:
    if config.anchor == "card":
        if config.fallback_metric:
            return FallbackAnchor(CardAnchor(), ModelMetricAnchor(config.metric_correction))
        return CardAnchor()
    if config.anchor == "metric":
        return ModelMetricAnchor(config.metric_correction)
    return RigAnchor(config.meters_per_unit)


def build_pipeline(
    config: PipelineConfig, device: str = "cuda", cache_dir: Path | None = None
) -> Pipeline:
    from weighealthy.recognition.qwen import QwenRecognizer
    from weighealthy.reconstruction import build_reconstructor
    from weighealthy.segmentation.sam3 import Sam3Segmenter

    return Pipeline(
        recognizer=QwenRecognizer(config.recognizer.model, device, config.recognizer.max_views),
        segmenter=Sam3Segmenter(config.segmenter.model, device, config.segmenter.threshold),
        reconstructor=build_reconstructor(
            config.reconstructor.name, config.reconstructor.model, device
        ),
        anchor=build_anchor(config.scale),
        table=FoodTable.load(),
        cell_size_m=config.estimation.cell_size_m,
        confidence_quantile=config.estimation.confidence_quantile,
        find_card=config.scale.anchor == "card",
        cache=StageCache(cache_dir) if cache_dir else NoCache(),
        recognizer_key=config.recognizer.model_dump_json(),
        segmenter_key=config.segmenter.model_dump_json(),
    )
