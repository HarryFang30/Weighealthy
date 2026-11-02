import numpy as np
from PIL import Image

from weighealthy.domain import View, ViewKind
from weighealthy.reconstruction.images import (
    crop_to_common_aspect,
    fixed_token_count,
    fixed_width,
    pixel_budget,
    to_model_array,
)


def _view(tmp_path, name: str, width: int, height: int) -> View:
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (width, height), (255, 0, 0)).save(path)
    return View(name, path, ViewKind.SIDE)


def test_mixed_aspect_ratios_are_cropped_to_the_narrowest(tmp_path):
    views = [_view(tmp_path, "top", 640, 480), _view(tmp_path, "side", 1920, 1080)]
    cropped = crop_to_common_aspect(views)
    assert cropped.crop_boxes == [(0, 0, 640, 480), (240, 0, 1680, 1080)]
    assert [image.size for image in cropped.images] == [(640, 480), (1440, 1080)]


def test_size_rules_match_upstream_input_sizes():
    assert fixed_width(518, 14)(16 / 9) == (518, 294)
    assert fixed_width(518, 14)(4 / 3) == (518, 392)
    assert pixel_budget(255_000, 14)(16 / 9) == (672, 378)
    assert fixed_token_count(32, 16)(16 / 9) == (688, 384)


def test_to_model_array_scales_to_unit_range(tmp_path):
    cropped = crop_to_common_aspect([_view(tmp_path, "a", 64, 48)])
    array = to_model_array(cropped, fixed_width(28, 14))
    assert array.shape == (1, 28, 28, 3)
    assert np.isclose(array[..., 0].max(), 1.0)
    assert array[..., 1].max() == 0.0
