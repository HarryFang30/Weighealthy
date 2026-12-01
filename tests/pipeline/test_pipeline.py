from dataclasses import replace

import numpy as np
import pytest

from fakes import (
    FakeDirectEstimator,
    FakeRecognizer,
    FakeReconstructor,
    FakeSegmenter,
    FixedAnchor,
)
from synthetic import top_down_scene
from weighealthy.domain import (
    DirectEstimate,
    Dish,
    DishError,
    Reconstruction,
    View,
    ViewKind,
    ViewMasks,
)
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import Pipeline, PipelineConfig
from weighealthy.pipeline.cache import StageCache, stage_key

DISH = Dish("dish_1", (View("top", "top.png", ViewKind.TOP_DOWN),))


def _pipeline(cache=None, direct=None) -> tuple[Pipeline, FakeRecognizer, FakeSegmenter, float]:
    reconstruction, masks, true_volume = top_down_scene(units_per_meter=2.0)
    recognizer = FakeRecognizer(["rice"])
    segmenter = FakeSegmenter(masks)
    pipeline = Pipeline(
        recognizer=recognizer,
        segmenter=segmenter,
        reconstructor=FakeReconstructor(reconstruction),
        anchor=FixedAnchor(0.5),
        table=FoodTable.load().with_densities({"rice": 0.7}),
        cache=cache,
        direct=direct,
    )
    return pipeline, recognizer, segmenter, true_volume


def test_pipeline_estimates_mass_and_energy_from_volume():
    pipeline, _, _, true_volume = _pipeline()
    estimate = pipeline.estimate(DISH)

    assert [food.label.vocabulary_entry for food in estimate.foods] == ["rice"]
    assert estimate.foods[0].volume_ml == pytest.approx(true_volume, rel=0.08)
    assert estimate.mass_g == pytest.approx(true_volume * 0.7, rel=0.08)
    assert estimate.energy_kcal == pytest.approx(true_volume * 0.7 * 1.3, rel=0.08)
    assert estimate.direct is None


def test_pipeline_adds_the_direct_estimate_to_the_measured_one():
    direct = FakeDirectEstimator('{"mass_g": 300, "energy_kcal": 450}')
    measured = _pipeline()[0].estimate(DISH)

    estimate = _pipeline(direct=direct)[0].estimate(DISH)

    assert estimate.direct == DirectEstimate(300.0, 450.0)
    assert estimate.mass_g == pytest.approx(measured.mass_g)


def test_an_unreadable_direct_answer_leaves_the_measured_estimate():
    pipeline = _pipeline(direct=FakeDirectEstimator("About 300 g."))[0]
    estimate = pipeline.estimate(DISH)

    assert estimate.direct is None
    assert estimate.mass_g > 0


@pytest.mark.parametrize(
    ("answer", "expected"),
    [('{"mass_g": 300, "energy_kcal": 450}', DirectEstimate(300.0, 450.0)), ("No idea.", None)],
)
def test_cache_keeps_direct_answers_readable_or_not(tmp_path, answer, expected):
    direct = FakeDirectEstimator(answer)
    pipeline = _pipeline(StageCache(tmp_path), direct)[0]
    pipeline.estimate(DISH)

    assert pipeline.estimate(DISH).direct == expected
    assert direct.calls == 1


def _two_view_pipeline(top_masks: ViewMasks) -> tuple[Pipeline, Dish, float]:
    """A Top-down View and a Side View whose points sit 3 cm off, as misaligned Views do."""
    reconstruction, masks, true_volume = top_down_scene()
    top = reconstruction.views[0]
    side = replace(top, view_id="side", points=top.points + np.array([0.03, 0.0, 0.0]))
    pipeline = Pipeline(
        recognizer=FakeRecognizer(["rice"]),
        segmenter=FakeSegmenter({"top": top_masks, "side": masks["top"]}),
        reconstructor=FakeReconstructor(Reconstruction((top, side), reconstruction.is_metric)),
        anchor=FixedAnchor(1.0),
        table=FoodTable.load().with_densities({"rice": 0.7}),
    )
    views = (View("top", "top.png", ViewKind.TOP_DOWN), View("side", "side.png", ViewKind.SIDE))
    return pipeline, Dish("dish_2", views), true_volume


def test_food_is_measured_on_the_top_down_view():
    _, masks, _ = top_down_scene()
    pipeline, dish, true_volume = _two_view_pipeline(masks["top"])
    estimate = pipeline.estimate(dish)
    assert estimate.foods[0].volume_ml == pytest.approx(true_volume, rel=0.08)


def test_side_views_are_measured_when_the_top_down_view_shows_no_food():
    _, masks, _ = top_down_scene()
    pipeline, dish, true_volume = _two_view_pipeline(
        ViewMasks(foods={}, vessel=masks["top"].vessel)
    )
    estimate = pipeline.estimate(dish)
    assert estimate.foods[0].volume_ml > 0


def test_cache_skips_recognition_and_segmentation_on_the_second_run(tmp_path):
    pipeline, recognizer, segmenter, _ = _pipeline(StageCache(tmp_path))
    first = pipeline.estimate(DISH)
    second = pipeline.estimate(DISH)

    assert recognizer.calls == 1
    assert segmenter.calls == 1
    assert second.mass_g == pytest.approx(first.mass_g)


def test_cache_round_trips_masks(tmp_path):
    cache = StageCache(tmp_path)
    mask = np.array([[True, False]])
    masks = {"A_001": ViewMasks(foods={"brown rice": mask}, vessel=~mask, card=None)}
    cache.masks("dish", "key", lambda: masks)

    loaded = cache.masks("dish", "key", lambda: pytest.fail("should come from the cache"))

    assert loaded["A_001"].foods["brown rice"].tolist() == mask.tolist()
    assert loaded["A_001"].vessel.tolist() == (~mask).tolist()
    assert loaded["A_001"].card is None


def test_pipeline_reports_a_dish_with_no_food_masks():
    reconstruction, _, _ = top_down_scene()
    pipeline = Pipeline(
        recognizer=FakeRecognizer(["rice"]),
        segmenter=FakeSegmenter({"top": ViewMasks(foods={})}),
        reconstructor=FakeReconstructor(reconstruction),
        anchor=FixedAnchor(0.5),
        table=FoodTable.load(),
    )
    with pytest.raises(DishError, match="rice"):
        pipeline.run(DISH)


def test_stage_key_depends_on_settings():
    assert stage_key(a=1, b=2) == stage_key(b=2, a=1)
    assert stage_key(a=1) != stage_key(a=2)


@pytest.mark.parametrize(
    "name",
    [
        "single_view",
        "multi_view",
        "multi_view_omega",
        "multi_view_omega_fused",
        "sensor_depth",
        "omnifood8k_omega_fused",
        "capture_mcard",
        "capture_mcard_single",
    ],
)
def test_shipped_configs_load(name):
    config = PipelineConfig.from_yaml(f"configs/{name}.yaml")
    assert config.name == name
    assert (config.direct is not None) == name.endswith("_fused")
    assert (config.estimation.densities == "sensor") == name.startswith("capture_")


def test_capture_mcard_keeps_every_point():
    # A phone photo's table outscores its food, so a share of the View would drop the food.
    config = PipelineConfig.from_yaml("configs/capture_mcard.yaml")
    assert config.estimation.confidence_quantile == 0.0


def test_with_foods_names_the_foods_on_the_same_models():
    pipeline, recognizer, segmenter, _ = _pipeline()
    result = pipeline.with_foods(["Rice "]).run(DISH)

    assert [label.name for label in result.labels] == ["rice"]
    assert recognizer.calls == 0
    assert segmenter.calls == 1
    pipeline.run(DISH)
    assert recognizer.calls == 1


def test_views_segmented_ahead_are_not_segmented_again():
    pipeline, _, segmenter, _ = _pipeline()
    ahead = pipeline.segment_view(DISH.views[0], ["rice"])
    assert segmenter.calls == 1

    estimate = pipeline.run(DISH, {"top": ahead}).estimate

    assert segmenter.calls == 1
    assert estimate == _pipeline()[0].estimate(DISH)


def test_with_confidence_quantile_keeps_other_points_on_the_same_models():
    reconstruction, masks, true_volume = top_down_scene(units_per_meter=2.0)
    view = reconstruction.views[0]
    # The table outscores the food, as in a phone photo.
    confidence = np.where(masks["top"].foods["rice"], 0.5, 1.0)
    scene = Reconstruction((replace(view, confidence=confidence),), reconstruction.is_metric)
    segmenter = FakeSegmenter(masks)
    pipeline = Pipeline(
        recognizer=FakeRecognizer(["rice"]),
        segmenter=segmenter,
        reconstructor=FakeReconstructor(scene),
        anchor=FixedAnchor(0.5),
        table=FoodTable.load(),
        confidence_quantile=0.5,
    )

    # The more confident half of the View holds none of the food.
    assert pipeline.estimate(DISH).foods == ()
    every_point = pipeline.with_confidence_quantile(0.0).estimate(DISH)
    assert every_point.foods[0].volume_ml == pytest.approx(true_volume, rel=0.08)
    assert segmenter.calls == 2
    # The first pipeline keeps its own quantile.
    assert pipeline.estimate(DISH).foods == ()


def test_named_foods_do_not_take_recognized_names_from_the_cache(tmp_path):
    pipeline, _, _, _ = _pipeline(cache=StageCache(tmp_path))
    pipeline.run(DISH)
    result = pipeline.with_foods(["rice", "egg"]).run(DISH)

    assert [label.name for label in result.labels] == ["rice", "egg"]
