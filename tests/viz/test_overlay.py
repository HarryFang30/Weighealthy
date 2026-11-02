import numpy as np
from PIL import Image

from weighealthy.domain import DishEstimate, FoodEstimate, FoodLabel
from weighealthy.viz.overlay import PANEL_WIDTH, render_breakdown


def test_render_adds_a_panel_and_tints_the_food(tmp_path):
    path = tmp_path / "view.png"
    Image.new("RGB", (200, 150), (10, 10, 10)).save(path)
    mask = np.zeros((150, 200), dtype=bool)
    mask[50:100, 50:150] = True
    estimate = DishEstimate(
        "dish_1", (FoodEstimate(FoodLabel("rice", "rice"), 100.0, 70.0, 91.0, 0.2, 19.6, 1.9),)
    )

    canvas = render_breakdown(path, {"rice": mask}, estimate)

    assert canvas.size == (200 + PANEL_WIDTH, 150)
    assert canvas.getpixel((60, 60)) != (10, 10, 10)
    assert canvas.getpixel((5, 5)) == (10, 10, 10)
