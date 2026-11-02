from pathlib import Path

from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit, side_views_upside_down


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
    assert side_views_upside_down("dish_1560357427")
    assert not side_views_upside_down("dish_1562691737")
