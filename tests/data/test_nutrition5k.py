from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from weighealthy.data import nutrition5k
from weighealthy.data.nutrition5k import (
    SENSOR_FOCAL_PX,
    Nutrition5k,
    OfficialSplit,
    load_sensor_depth,
    side_views_upside_down,
)
from weighealthy.domain import ViewSetSpec


def test_load_sensor_depth_converts_units_and_drops_outliers(tmp_path):
    raw = np.array([[3500, 0], [65535, 4100]], dtype=np.uint16)
    Image.fromarray(raw).save(tmp_path / "depth.png")
    depth = load_sensor_depth(tmp_path / "depth.png")
    assert np.isclose(depth[0, 0], 0.35)
    assert depth[1, 0] == 0
    assert np.isclose(depth[1, 1], 0.41)


def _write_dataset(root: Path) -> None:
    (root / "metadata").mkdir(parents=True)
    (root / "dish_ids" / "splits").mkdir(parents=True)
    (root / "metadata" / "dish_metadata_cafe1.csv").write_text(
        "dish_1561662216,300.5,193.0,12.3,28.2,18.6,"
        "ingr_0000000508,soy sauce,3.0,1.6,0.01,0.1,0.2,"
        "ingr_0000000122,chicken,100.0,165.0,3.6,0.0,31.0\n"
    )
    (root / "metadata" / "dish_metadata_cafe2.csv").write_text(
        "dish_1571931457,50.0,100.0,1.0,2.0,3.0,ingr_0000000001,apple,100.0,50.0,1.0,2.0,3.0\n"
    )
    (root / "dish_ids" / "splits" / "depth_test_ids.txt").write_text(
        "dish_1561662216\ndish_1571931457\n"
    )


def test_labels_parse_totals_and_ingredients(tmp_path):
    _write_dataset(tmp_path)
    label = Nutrition5k(tmp_path).labels()["dish_1561662216"]
    assert label.energy_kcal == 300.5
    assert label.mass_g == 193.0
    assert [ingredient.name for ingredient in label.ingredients] == ["soy sauce", "chicken"]
    assert label.ingredients[1].grams == 100.0
    assert label.timestamp == 1561662216


def test_split_lists_dish_ids(tmp_path):
    _write_dataset(tmp_path)
    ids = Nutrition5k(tmp_path).split(OfficialSplit.DEPTH_TEST)
    assert ids == ["dish_1561662216", "dish_1571931457"]


def test_completeness_needs_top_down_and_four_videos(tmp_path):
    dataset = Nutrition5k(tmp_path)
    dish = "dish_1"
    for camera in "ABC":
        path = dataset.side_video(dish, camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for path in (dataset.top_down_rgb(dish), dataset.top_down_depth(dish)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert not dataset.is_complete(dish)
    dataset.side_video(dish, "D").touch()
    assert dataset.is_complete(dish)


def test_early_side_cameras_are_upside_down():
    assert side_views_upside_down("dish_1562169729")
    assert not side_views_upside_down("dish_1562615153")


def test_interrupted_extraction_is_not_reused(tmp_path, monkeypatch):
    dataset = Nutrition5k(tmp_path / "data")
    for camera in "AB":
        path = dataset.side_video("dish_1", camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def interrupted(videos, count, output_dir, upside_down):
        output_dir.mkdir(parents=True)
        (output_dir / "A_000.jpg").touch()
        raise KeyboardInterrupt

    monkeypatch.setattr(nutrition5k, "extract_side_views", interrupted)
    spec = ViewSetSpec(top_down=False, side_count=4)
    with pytest.raises(KeyboardInterrupt):
        dataset.dish("dish_1", spec, tmp_path / "views")

    def complete(videos, count, output_dir, upside_down):
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in ("A_000", "A_009", "B_000", "B_009"):
            (output_dir / f"{name}.jpg").touch()

    monkeypatch.setattr(nutrition5k, "extract_side_views", complete)
    dish = dataset.dish("dish_1", spec, tmp_path / "views")
    assert [view.id for view in dish.views] == ["A_000", "A_009", "B_000", "B_009"]


def test_top_down_view_states_the_sensor_focal_length(tmp_path):
    dataset = Nutrition5k(tmp_path)
    dish = dataset.dish("dish_1", ViewSetSpec(top_down=True, side_count=0), tmp_path / "views")
    assert dish.views[0].focal_length_px == SENSOR_FOCAL_PX
