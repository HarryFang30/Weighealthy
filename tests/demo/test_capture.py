import io

import pytest
from PIL import ExifTags, Image

from weighealthy.data.captures import load_capture
from weighealthy.demo.capture import MAX_SIDE_PX, PhotoError, save_capture, save_photo


def _photo(size=(400, 300), orientation=None, focal_mm=None, form="JPEG") -> bytes:
    image = Image.new("RGB", size, "white")
    image.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    if orientation:
        exif[ExifTags.Base.Orientation] = orientation
    if focal_mm:
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = focal_mm
    buffer = io.BytesIO()
    image.save(buffer, form, exif=exif)
    return buffer.getvalue()


def test_a_photo_is_saved_upright_with_its_focal_length(tmp_path):
    # Orientation 6 is how a phone held upright stores a photo: rotate it a quarter turn to view.
    save_photo(_photo(orientation=6, focal_mm=24), tmp_path / "top.jpg")

    with Image.open(tmp_path / "top.jpg") as saved:
        assert saved.size == (300, 400)
        assert ExifTags.Base.Orientation not in saved.getexif()
        assert saved.getexif().get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] == 24


def test_a_large_photo_is_shrunk_to_the_measured_size(tmp_path):
    save_photo(_photo(size=(4000, 3000), form="PNG"), tmp_path / "top.jpg")

    with Image.open(tmp_path / "top.jpg") as saved:
        assert saved.format == "JPEG"
        assert saved.size == (MAX_SIDE_PX, MAX_SIDE_PX * 3 // 4)


def test_a_file_that_is_no_photo_is_refused(tmp_path):
    with pytest.raises(PhotoError, match="not a photo"):
        save_photo(b"not an image", tmp_path / "top.jpg")


def test_a_capture_holds_the_top_down_view_and_the_side_views_in_order(tmp_path):
    capture = save_capture(tmp_path, _photo(), [_photo(), _photo()])
    dish = load_capture(capture)

    assert capture.parent == tmp_path
    assert [view.id for view in dish.views] == ["top", "01", "02"]
    assert save_capture(tmp_path, _photo(), []) != capture
