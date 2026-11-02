import numpy as np
import pytest
from PIL import Image

from weighealthy.data.nutrition5k import SENSOR_FOCAL_PX, SENSOR_UNITS_PER_METER
from weighealthy.domain import DishError, View, ViewKind, ViewMasks
from weighealthy.estimation.points import collect_points
from weighealthy.estimation.support import fit_dish_frame, fit_support_surface
from weighealthy.estimation.volume import integrate_food_volumes
from weighealthy.reconstruction.sensor import SensorDepthReconstructor

PLATE_M = 0.40
FOOD_HEIGHT_M = 0.03


def _capture(tmp_path) -> tuple[View, ViewMasks, float]:
    """A plate 5 cm above the table with a 3 cm box of food, as the overhead sensor stores it."""
    depth = np.full((480, 640), 0.45)
    vessel = np.zeros(depth.shape, dtype=bool)
    vessel[60:420, 120:520] = True
    food = np.zeros(depth.shape, dtype=bool)
    food[180:300, 260:380] = True
    depth[vessel] = PLATE_M
    depth[food] = PLATE_M - FOOD_HEIGHT_M
    depth[:20, :20] = 0
    (tmp_path / "dish").mkdir()
    raw = np.round(depth * SENSOR_UNITS_PER_METER).astype(np.uint16)
    Image.fromarray(raw).save(tmp_path / "dish" / "depth_raw.png")

    footprint_m2 = food.sum() * ((PLATE_M - FOOD_HEIGHT_M) / SENSOR_FOCAL_PX) ** 2
    view = View("top", tmp_path / "dish" / "rgb.png", ViewKind.TOP_DOWN)
    return view, ViewMasks(foods={"rice": food}, vessel=vessel), footprint_m2 * FOOD_HEIGHT_M * 1e6


def test_sensor_depth_is_a_metric_reconstruction_of_the_top_down_view(tmp_path):
    view, _, _ = _capture(tmp_path)
    reconstruction = SensorDepthReconstructor().reconstruct([view])
    top = reconstruction.view("top")

    assert reconstruction.is_metric
    assert top.points[240, 320, 2] == pytest.approx(PLATE_M - FOOD_HEIGHT_M)
    assert top.confidence[0, 0] == 0
    assert top.confidence[240, 320] == 1


def test_the_pipeline_measures_food_volume_on_sensor_depth(tmp_path):
    view, masks, true_volume = _capture(tmp_path)
    reconstruction = SensorDepthReconstructor().reconstruct([view])

    points = collect_points(reconstruction, {"top": masks}, meters_per_unit=1.0)
    frame = fit_dish_frame(points.support, points.camera_centers)
    local = {name: frame.to_local(found) for name, found in points.foods.items()}
    surface = fit_support_surface(frame.to_local(points.support), local.values())

    assert integrate_food_volumes(local, surface)["rice"] == pytest.approx(true_volume, rel=0.08)


def test_sensor_depth_needs_the_top_down_view(tmp_path):
    side = View("A_001", tmp_path / "A_001.jpg", ViewKind.SIDE)
    with pytest.raises(DishError):
        SensorDepthReconstructor().reconstruct([side])
