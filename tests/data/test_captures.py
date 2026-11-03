import pytest
from PIL import ExifTags, Image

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
    # Empty files hold no EXIF.
    assert dish.views[0].focal_length_px is None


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


def test_load_capture_reads_the_focal_length_from_exif(tmp_path):
    dish_dir = tmp_path / "lunch"
    dish_dir.mkdir()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = 26
    Image.new("RGB", (400, 300)).save(dish_dir / "top.jpg", exif=exif)
    # 26 mm across the full frame's 43.27 mm diagonal, here 500 pixels.
    top = load_capture(dish_dir).views[0]
    assert top.focal_length_px == pytest.approx(26 * 500 / 43.267, rel=1e-4)
