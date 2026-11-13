"""Assemble a Pipeline from its configuration. Models load only here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline.cache import NoCache, StageCache
from weighealthy.pipeline.config import PipelineConfig, ScaleConfig
from weighealthy.pipeline.pipeline import Pipeline
from weighealthy.recognition.given import GivenFoods, UnnamedFoods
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
    if config.meters_per_unit is None:
        raise ValueError("The rig anchor needs meters_per_unit.")
    return RigAnchor(config.meters_per_unit)


def build_pipeline(
    config: PipelineConfig,
    device: str = "cuda",
    cache_dir: Path | None = None,
    food_names: Sequence[str] | None = None,
    recognize: bool = True,
    densities: Mapping[str, float] | None = None,
) -> Pipeline:
    """Load the configured models.

    Given food_names, the pipeline uses them instead of recognizing the foods. With recognize
    off it loads no recognizer either, and each Dish's foods are named through
    Pipeline.with_foods. In both cases the vision-language model loads only if the configuration
    asks for a Direct Estimate.

    Given densities, such as those fitted on a setup's own foods, the entries they name take
    them instead of the configured ones.
    """
    from weighealthy.recognition.qwen import QwenChat, QwenDirectEstimator, QwenRecognizer
    from weighealthy.reconstruction import build_reconstructor
    from weighealthy.segmentation.sam3 import Sam3Segmenter

    given = GivenFoods(food_names) if food_names is not None else None
    # One copy of the vision-language model answers both questions.
    recognizes = given is None and recognize
    chat = None
    if recognizes or config.direct is not None:
        chat = QwenChat(config.recognizer.model, device)
    direct = QwenDirectEstimator(chat, config.direct.max_views) if config.direct else None
    if given is not None:
        recognizer, recognizer_key = given, given.cache_key
    elif recognizes:
        recognizer = QwenRecognizer(chat, config.recognizer.max_views)
        recognizer_key = config.recognizer.model_dump_json()
    else:
        recognizer, recognizer_key = UnnamedFoods(), "unnamed"
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, device
    )
    if config.reconstructor.known_focal_length:
        reconstructor = KnownFocalLength(reconstructor)
    table = FoodTable.load(config.estimation.densities)
    return Pipeline(
        recognizer=recognizer,
        segmenter=Sam3Segmenter(
            config.segmenter.model, device, config.segmenter.threshold, config.segmenter.split
        ),
        reconstructor=reconstructor,
        anchor=build_anchor(config.scale),
        table=table.with_densities(densities) if densities else table,
        cell_size_m=config.estimation.cell_size_m,
        confidence_quantile=config.estimation.confidence_quantile,
        find_card=config.scale.anchor == "card",
        cache=StageCache(cache_dir) if cache_dir else NoCache(),
        recognizer_key=recognizer_key,
        segmenter_key=config.segmenter.cache_key(),
        direct=direct,
        direct_key=config.model_dump_json(include={"recognizer": {"model"}, "direct": True}),
    )
