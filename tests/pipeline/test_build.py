"""build_pipeline with stand-ins for the model modules, which need a GPU stack to import."""

import sys
from types import ModuleType

import pytest

from fakes import FakeReconstructor, FakeSegmenter
from synthetic import top_down_scene
from weighealthy.domain import Dish, View, ViewKind
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline.build import build_anchor, build_pipeline
from weighealthy.pipeline.config import (
    DirectConfig,
    EstimationConfig,
    PipelineConfig,
    ScaleConfig,
    SegmenterConfig,
)
from weighealthy.recognition.base import RecognitionError

DISH = Dish("dish_1", (View("top", "top.png", ViewKind.TOP_DOWN),))
RIG = ScaleConfig(anchor="rig", meters_per_unit=0.5)


@pytest.fixture
def loaded(monkeypatch) -> list[str]:
    """Replace the models with fakes and return the names of those that load, in order."""
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    names: list[str] = []

    def model(name, instance=None):
        def load(*args, **kwargs):
            names.append(name)
            return instance

        return load

    qwen = ModuleType("weighealthy.recognition.qwen")
    qwen.QwenChat = model("vision-language model")
    qwen.QwenRecognizer = model("recognizer")
    qwen.QwenDirectEstimator = model("direct estimator")
    sam3 = ModuleType("weighealthy.segmentation.sam3")
    sam3.Sam3Segmenter = model("segmenter", FakeSegmenter(masks))
    monkeypatch.setitem(sys.modules, "weighealthy.recognition.qwen", qwen)
    monkeypatch.setitem(sys.modules, "weighealthy.segmentation.sam3", sam3)
    monkeypatch.setattr(
        "weighealthy.reconstruction.build_reconstructor",
        model("reconstructor", FakeReconstructor(reconstruction)),
    )
    return names


def test_given_foods_replace_recognition_and_the_vision_language_model(loaded):
    sensor = EstimationConfig(densities="sensor")
    config = PipelineConfig(name="given", scale=RIG, estimation=sensor)
    result = build_pipeline(config, "cpu", food_names=["Rice"]).run(DISH)

    assert set(loaded) == {"segmenter", "reconstructor"}
    assert [label.name for label in result.labels] == ["rice"]
    food = result.estimate.foods[0]
    sensor_density = FoodTable.load("sensor").record("rice").density_g_per_ml
    assert food.mass_g == pytest.approx(food.volume_ml * sensor_density)


def test_fitted_densities_replace_the_configured_ones_for_the_entries_they_name(loaded):
    config = PipelineConfig(name="fitted", scale=RIG)
    result = build_pipeline(config, "cpu", food_names=["rice"], densities={"rice": 0.42}).run(DISH)

    food = result.estimate.foods[0]
    assert food.mass_g == pytest.approx(food.volume_ml * 0.42)


def test_a_direct_estimate_still_loads_the_vision_language_model(loaded):
    config = PipelineConfig(name="fused", direct=DirectConfig(), scale=RIG)
    build_pipeline(config, "cpu", food_names=["rice"])

    assert "vision-language model" in loaded
    assert "recognizer" not in loaded


def test_the_configured_split_reaches_the_segmenter_and_its_cache_key(loaded, monkeypatch):
    built = []

    def segmenter(*args, **kwargs):
        built.append(args)
        return FakeSegmenter({})

    monkeypatch.setattr(sys.modules["weighealthy.segmentation.sam3"], "Sam3Segmenter", segmenter)
    config = PipelineConfig(name="soft", scale=RIG, segmenter=SegmenterConfig(split="softnorm"))
    build_pipeline(config, "cpu", food_names=["rice"])

    assert built[0][-1] == "softnorm"


@pytest.mark.parametrize(
    ("anchor", "setting"), [("rig", "meters_per_unit"), ("camera_height", "camera_height_m")]
)
def test_an_anchor_without_its_setting_is_refused_before_any_dish_runs(anchor, setting):
    with pytest.raises(ValueError, match=setting):
        build_anchor(ScaleConfig(anchor=anchor))


def test_the_default_split_keeps_the_cache_keys_from_before_the_option():
    assert SegmenterConfig().cache_key() == '{"model":"facebook/sam3","threshold":0.5}'
    assert "softnorm" in SegmenterConfig(split="softnorm").cache_key()


def test_a_pipeline_without_a_recognizer_takes_its_foods_by_name(loaded):
    config = PipelineConfig(name="named", scale=RIG)
    pipeline = build_pipeline(config, "cpu", recognize=False)

    assert set(loaded) == {"segmenter", "reconstructor"}
    with pytest.raises(RecognitionError, match="Name the foods"):
        pipeline.run(DISH)
    assert [label.name for label in pipeline.with_foods(["rice"]).run(DISH).labels] == ["rice"]
