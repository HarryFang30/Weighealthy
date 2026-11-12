import numpy as np
from PIL import Image

from weighealthy.domain import DishEstimate, FoodEstimate, FoodLabel
from weighealthy.viz.overlay import (
    DARK_INK,
    LIGHT_INK,
    PALETTE,
    PANEL_WIDTH,
    food_colors,
    marker_ink,
    render_breakdown,
)


def _scene(tmp_path):
    path = tmp_path / "view.png"
    Image.new("RGB", (200, 150), (10, 10, 10)).save(path)
    mask = np.zeros((150, 200), dtype=bool)
    mask[50:100, 50:150] = True
    estimate = DishEstimate(
        "dish_1", (FoodEstimate(FoodLabel("rice", "rice"), 100.0, 70.0, 91.0, 0.2, 19.6, 1.9),)
    )
    return path, mask, estimate


def test_render_adds_a_panel_and_tints_the_food(tmp_path):
    path, mask, estimate = _scene(tmp_path)

    canvas = render_breakdown(path, {"rice": mask}, estimate)

    assert canvas.size == (200 + PANEL_WIDTH, 150)
    assert canvas.getpixel((60, 60)) != (10, 10, 10)
    assert canvas.getpixel((5, 5)) == (10, 10, 10)


def test_render_without_the_panel_is_the_view_with_its_marker(tmp_path):
    path, mask, estimate = _scene(tmp_path)

    canvas = render_breakdown(path, {"rice": mask}, estimate, panel=False)

    assert canvas.size == (200, 150)
    # The marker sits at the food's centre, in the colour the food is listed in.
    assert canvas.getpixel((91, 75)) == food_colors(estimate)["rice"] == PALETTE[0]
    assert canvas.getpixel((5, 5)) == (10, 10, 10)


def test_a_marker_takes_the_ink_that_reads_on_its_colour():
    assert marker_ink((240, 200, 70)) == DARK_INK
    assert marker_ink((155, 89, 182)) == LIGHT_INK
