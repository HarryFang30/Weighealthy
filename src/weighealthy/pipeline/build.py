"""Assemble a Pipeline from its configuration. Models load only here."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline.cache import NoCache, StageCache
from weighealthy.pipeline.config import PipelineConfig, ScaleConfig
from weighealthy.pipeline.pipeline import Pipeline
from weighealthy.recognition.given import GivenFoods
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
    config: PipelineConfig,
    device: str = "cuda",
    cache_dir: Path | None = None,
    food_names: Sequence[str] | None = None,
) -> Pipeline:
    """Load the configured models.

    Given food_names, the pipeline uses them instead of recognizing the foods, and the
    vision-language model loads only if the configuration asks for a Direct Estimate.
    """
    from weighealthy.recognition.qwen import QwenChat, QwenDirectEstimator, QwenRecognizer
    from weighealthy.reconstruction import build_reconstructor
    from weighealthy.segmentation.sam3 import Sam3Segmenter

    given = GivenFoods(food_names) if food_names is not None else None
    # One copy of the vision-language model answers both questions.
    chat = None
    if given is None or config.direct is not None:
        chat = QwenChat(config.recognizer.model, device)
    direct = QwenDirectEstimator(chat, config.direct.max_views) if config.direct else None
    if given is None:
        recognizer = QwenRecognizer(chat, config.recognizer.max_views)
        recognizer_key = config.recognizer.model_dump_json()
    else:
        recognizer = given
        recognizer_key = json.dumps({"given": given.names})
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, device
    )
    if config.reconstructor.known_focal_length:
        reconstructor = KnownFocalLength(reconstructor)
    return Pipeline(
        recognizer=recognizer,
        segmenter=Sam3Segmenter(
            config.segmenter.model, device, config.segmenter.threshold, config.segmenter.split
        ),
        reconstructor=reconstructor,
        anchor=build_anchor(config.scale),
        table=FoodTable.load(config.estimation.densities),
        cell_size_m=config.estimation.cell_size_m,
        confidence_quantile=config.estimation.confidence_quantile,
        find_card=config.scale.anchor == "card",
        cache=StageCache(cache_dir) if cache_dir else NoCache(),
        recognizer_key=recognizer_key,
        segmenter_key=config.segmenter.cache_key(),
        direct=direct,
        direct_key=config.model_dump_json(include={"recognizer": {"model"}, "direct": True}),
    )
