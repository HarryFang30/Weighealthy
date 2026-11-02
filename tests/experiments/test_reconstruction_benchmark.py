import numpy as np
from PIL import Image

from weighealthy.experiments.reconstruction_benchmark import (
    compare_depth,
    dish_region,
    fit_depth_plane,
    load_sensor_depth,
)


def _scene() -> np.ndarray:
    """A background at 41 cm, a plate at 35 cm and 2 cm of food on it, in meters."""
    depth = np.full((120, 160), 0.41, dtype=np.float32)
    depth[20:100, 30:130] = 0.35
    depth[50:70, 60:100] = 0.33
    return depth


def test_load_sensor_depth_converts_units_and_drops_outliers(tmp_path):
    raw = np.array([[3500, 0], [65535, 4100]], dtype=np.uint16)
    Image.fromarray(raw).save(tmp_path / "depth.png")
    depth = load_sensor_depth(tmp_path / "depth.png")
    assert np.isclose(depth[0, 0], 0.35)
    assert depth[1, 0] == 0
    assert np.isclose(depth[1, 1], 0.41)


def test_dish_region_excludes_the_background():
    region = dish_region(_scene())
    assert region[60, 80]
    assert region[30, 40]
    assert not region[0, 0]


def test_fit_depth_plane_finds_the_plate_despite_food():
    scene = _scene()
    plane = fit_depth_plane(scene, dish_region(scene))
    assert np.allclose(plane, 0.35, atol=1e-4)


def test_perfect_prediction_up_to_scale_has_no_error():
    scene = _scene()
    metrics = compare_depth(scene * 2.5, scene)
    assert np.isclose(metrics["scale"], 0.4)
    assert metrics["height_mae_mm"] < 0.1
    assert metrics["volume_error_pct"] < 0.5


def test_flattened_prediction_reports_volume_error():
    scene = _scene()
    flat = scene.copy()
    flat[50:70, 60:100] = 0.34
    metrics = compare_depth(flat, scene)
    assert metrics["height_mae_mm"] > 5
    assert 40 < metrics["volume_error_pct"] < 60
