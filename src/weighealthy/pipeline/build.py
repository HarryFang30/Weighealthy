"""Assemble a Pipeline from its configuration. Models load only here."""

from __future__ import annotations

from pathlib import Path

from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline.cache import NoCache, StageCache
from weighealthy.pipeline.config import PipelineConfig, ScaleConfig
from weighealthy.pipeline.pipeline import Pipeline
from weighealthy.reconstruction.focal import KnownFocalLength
from weighealthy.scale import (
    CameraHeightAnchor,
    CardAnchor,
    FallbackAnchor,
    ModelMetricAnchor,
    RigAnchor,
    ScaleAnchor,
)


def build_anchor(config: ScaleConfig) -> ScaleAnchor:
    if config.anchor == "camera_height":
        if config.camera_height_m is None:
            raise ValueError("The camera_height anchor needs camera_height_m.")
        return CameraHeightAnchor(config.camera_height_m)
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
    from weighealthy.recognition.qwen import QwenChat, QwenDirectEstimator, QwenRecognizer
    from weighealthy.reconstruction import build_reconstructor
    from weighealthy.segmentation.sam3 import Sam3Segmenter

    # One copy of the vision-language model answers both questions.
    chat = QwenChat(config.recognizer.model, device)
    direct = QwenDirectEstimator(chat, config.direct.max_views) if config.direct else None
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, device
    )
    if config.reconstructor.known_focal_length:
        reconstructor = KnownFocalLength(reconstructor)
    return Pipeline(
        recognizer=QwenRecognizer(chat, config.recognizer.max_views),
        segmenter=Sam3Segmenter(config.segmenter.model, device, config.segmenter.threshold),
        reconstructor=reconstructor,
        anchor=build_anchor(config.scale),
        table=FoodTable.load(),
        cell_size_m=config.estimation.cell_size_m,
        confidence_quantile=config.estimation.confidence_quantile,
        find_card=config.scale.anchor == "card",
        cache=StageCache(cache_dir) if cache_dir else NoCache(),
        recognizer_key=config.recognizer.model_dump_json(),
        segmenter_key=config.segmenter.model_dump_json(),
        direct=direct,
        direct_key=config.model_dump_json(include={"recognizer": {"model"}, "direct": True}),
    )
