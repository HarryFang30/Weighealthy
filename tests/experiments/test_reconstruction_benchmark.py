import numpy as np
import pytest
from PIL import Image

from weighealthy.domain import ReconstructedView
from weighealthy.experiments.reconstruction_benchmark import (
    compare_depth,
    dish_region,
    fit_depth_plane,
    load_sensor_depth,
    view_focal_length,
)
from weighealthy.reconstruction.geometry import unproject_depth

FOCAL = 200.0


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
    metrics = compare_depth(scene * 2.5, scene, FOCAL, FOCAL)
    assert np.isclose(metrics["scale"], 0.4)
    assert metrics["height_mae_mm"] < 0.1
    assert metrics["volume_error_pct"] < 0.5


def test_flattened_prediction_reports_volume_error():
    scene = _scene()
    flat = scene.copy()
    flat[50:70, 60:100] = 0.34
    metrics = compare_depth(flat, scene, FOCAL, FOCAL)
    assert metrics["height_mae_mm"] > 5
    assert 40 < metrics["volume_error_pct"] < 60


def test_wrong_focal_length_changes_the_volume():
    scene = _scene()
    metrics = compare_depth(scene, scene, FOCAL * 1.1, FOCAL)
    assert metrics["volume_ratio"] == pytest.approx(1 / 1.21, rel=0.01)


def test_flat_scene_has_no_volume_metrics():
    flat = np.full((60, 80), 0.35, dtype=np.float32)
    flat[:, :8] = 0.41
    metrics = compare_depth(flat, flat, FOCAL, FOCAL)
    assert np.isnan(metrics["volume_error_pct"])


def test_view_focal_length_recovers_the_intrinsics():
    depth = np.full((60, 80), 0.5)
    intrinsics = np.array([[FOCAL, 0, 40.0], [0, FOCAL, 30.0], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    view = ReconstructedView(
        view_id="top",
        points=unproject_depth(depth, intrinsics, pose),
        depth=depth,
        confidence=np.ones_like(depth),
        world_from_camera=pose,
        crop_box=(0, 0, 80, 60),
    )
    assert view_focal_length(view) == pytest.approx(FOCAL)
