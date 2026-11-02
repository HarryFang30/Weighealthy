from weighealthy.data.captures import load_capture, load_capture_labels
from weighealthy.domain import ViewKind


def test_load_capture_finds_top_and_side_views(tmp_path):
    dish_dir = tmp_path / "lunch"
    (dish_dir / "views").mkdir(parents=True)
    (dish_dir / "top.jpg").touch()
    (dish_dir / "views" / "b.jpg").touch()
    (dish_dir / "views" / "a.png").touch()
    (dish_dir / "views" / "notes.txt").touch()

    dish = load_capture(dish_dir)

    assert dish.id == "lunch"
    assert [view.id for view in dish.views] == ["top", "a", "b"]
    assert dish.views[0].kind is ViewKind.TOP_DOWN
    assert dish.views[1].kind is ViewKind.SIDE


def test_load_capture_can_select_only_the_top_view(tmp_path):
    dish_dir = tmp_path / "lunch"
    (dish_dir / "views").mkdir(parents=True)
    (dish_dir / "top.jpg").touch()
    (dish_dir / "views" / "a.jpg").touch()
    assert [view.id for view in load_capture(dish_dir, include_side=False).views] == ["top"]


def test_capture_labels_allow_missing_energy(tmp_path):
    (tmp_path / "labels.csv").write_text("dish_id,mass_g,energy_kcal\nlunch,350,\ndinner,500,720\n")
    labels = load_capture_labels(tmp_path)
    assert labels["lunch"].energy_kcal is None
    assert labels["dinner"].energy_kcal == 720.0
