import numpy as np
import pytest

from fakes import FakeRecognizer, FakeReconstructor, FakeSegmenter, FixedAnchor
from synthetic import top_down_scene
from weighealthy.domain import Dish, DishError, View, ViewKind, ViewMasks
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import Pipeline, PipelineConfig
from weighealthy.pipeline.cache import StageCache, stage_key

DISH = Dish("dish_1", (View("top", "top.png", ViewKind.TOP_DOWN),))


def _pipeline(cache=None) -> tuple[Pipeline, FakeRecognizer, FakeSegmenter, float]:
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
    )
    return pipeline, recognizer, segmenter, true_volume


def test_pipeline_estimates_mass_and_energy_from_volume():
    pipeline, _, _, true_volume = _pipeline()
    estimate = pipeline.estimate(DISH)

    assert [food.label.vocabulary_entry for food in estimate.foods] == ["rice"]
    assert estimate.foods[0].volume_ml == pytest.approx(true_volume, rel=0.08)
    assert estimate.mass_g == pytest.approx(true_volume * 0.7, rel=0.08)
    assert estimate.energy_kcal == pytest.approx(true_volume * 0.7 * 1.3, rel=0.08)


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
    ["single_view", "multi_view", "multi_view_omega", "capture_mcard", "capture_mcard_single"],
)
def test_shipped_configs_load(name):
    config = PipelineConfig.from_yaml(f"configs/{name}.yaml")
    assert config.name == name
