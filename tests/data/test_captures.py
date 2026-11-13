import pytest
from PIL import ExifTags, Image

from weighealthy.data.captures import (
    WeighedFood,
    load_capture,
    load_capture_labels,
    load_weighed_foods,
)
from weighealthy.domain import ViewKind, ViewSetSpec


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
    # Empty files hold no EXIF.
    assert dish.views[0].focal_length_px is None


def test_load_capture_can_select_only_the_top_view(tmp_path):
    dish_dir = tmp_path / "lunch"
    (dish_dir / "views").mkdir(parents=True)
    (dish_dir / "top.jpg").touch()
    (dish_dir / "views" / "a.jpg").touch()
    top_only = ViewSetSpec(top_down=True, side_count=0)
    assert [view.id for view in load_capture(dish_dir, top_only).views] == ["top"]
    # A capture keeps every Side View it holds, whatever count the spec names.
    sides_only = ViewSetSpec(top_down=False, side_count=8)
    assert [view.id for view in load_capture(dish_dir, sides_only).views] == ["a"]


def test_capture_labels_allow_missing_energy(tmp_path):
    (tmp_path / "labels.csv").write_text("dish_id,mass_g,energy_kcal\nlunch,350,\ndinner,500,720\n")
    labels = load_capture_labels(tmp_path)
    assert labels["lunch"].energy_kcal is None
    assert labels["dinner"].energy_kcal == 720.0


def test_load_capture_reads_the_focal_length_from_exif(tmp_path):
    dish_dir = tmp_path / "lunch"
    dish_dir.mkdir()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = 26
    Image.new("RGB", (400, 300)).save(dish_dir / "top.jpg", exif=exif)
    # 26 mm across the full frame's 43.27 mm diagonal, here 500 pixels.
    top = load_capture(dish_dir).views[0]
    assert top.focal_length_px == pytest.approx(26 * 500 / 43.267, rel=1e-4)


def test_weighed_foods_are_read_with_the_names_they_are_given_under(tmp_path):
    (tmp_path / "foods.csv").write_text(
        "dish_id,set,food,grams,names\n"
        "fruit,calibration,melon,165.0,Cantaloupe; honeydew melon\n"
        "lunch,test,green_beans,41.7,\n"
        "lunch,test,rice,51.1,rice\n"
    )

    foods = load_weighed_foods(tmp_path)

    assert foods["fruit"] == [
        WeighedFood("melon", 165.0, ("cantaloupe", "honeydew melon"), "calibration")
    ]
    assert [food.names for food in foods["lunch"]] == [("green beans",), ("rice",)]


def test_weighed_foods_need_only_the_dish_the_food_and_its_grams(tmp_path):
    (tmp_path / "foods.csv").write_text("dish_id,food,grams\nlunch,french_fries,75.3\n")

    assert load_weighed_foods(tmp_path) == {
        "lunch": [WeighedFood("french_fries", 75.3, ("french fries",))]
    }
