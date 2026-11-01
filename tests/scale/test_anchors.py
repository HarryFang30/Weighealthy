import numpy as np
import pytest

from synthetic import top_down_scene
from weighealthy.domain import ReconstructedView, Reconstruction, View, ViewKind, ViewMasks
from weighealthy.reconstruction.geometry import from_depth_maps
from weighealthy.scale import CardAnchor, ModelMetricAnchor, RigAnchor, ScaleError
from weighealthy.scale.card import CARD_LENGTH_M, CARD_WIDTH_M, rectangle_extent


def _pose_at(center: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = center
    return pose


def _view(view_id: str, center: np.ndarray, depth: np.ndarray | None = None) -> ReconstructedView:
    depth = np.ones((4, 8)) if depth is None else depth
    return ReconstructedView(
        view_id=view_id,
        points=np.zeros((*depth.shape, 3)),
        depth=depth,
        confidence=np.ones(depth.shape),
        world_from_camera=_pose_at(center),
        crop_box=(0, 0, depth.shape[1], depth.shape[0]),
    )


def test_rectangle_extent_measures_a_rotated_tilted_card():
    u, v = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 120))
    flat = np.stack([u.ravel() * 4.0, v.ravel() * 2.5, np.zeros(u.size)], axis=1)
    angle, tilt = 0.6, 0.4
    spin = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    lean = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    points = flat @ (lean @ spin).T + 5.0

    long_side, short_side = rectangle_extent(points)

    assert long_side == pytest.approx(8.0, rel=0.02)
    assert short_side == pytest.approx(5.0, rel=0.02)


def _card_scene(units_per_meter: float) -> tuple[Reconstruction, dict[str, ViewMasks]]:
    width, height = 400, 300
    focal = 800.0
    depth_m = 0.3
    long_px = int(CARD_LENGTH_M / depth_m * focal)
    short_px = int(CARD_WIDTH_M / depth_m * focal)
    card = np.zeros((height, width), dtype=bool)
    card[100 : 100 + short_px, 100 : 100 + long_px] = True

    reconstruction = from_depth_maps(
        [View("top", "top.png", ViewKind.TOP_DOWN)],
        crop_boxes=[(0, 0, width, height)],
        depth=np.full((1, height, width), depth_m * units_per_meter),
        confidence=np.ones((1, height, width)),
        camera_from_world=np.eye(4)[:3][None],
        intrinsics=np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])[None],
    )
    return reconstruction, {"top": ViewMasks(foods={}, card=card)}


def test_card_anchor_recovers_the_scale():
    reconstruction, masks = _card_scene(units_per_meter=2.5)
    assert CardAnchor().meters_per_unit(reconstruction, masks) == pytest.approx(0.4, rel=0.02)


def test_card_anchor_rejects_a_wrong_shape_and_a_missing_card():
    reconstruction, masks = _card_scene(units_per_meter=1.0)
    square = np.zeros((300, 400), dtype=bool)
    square[100:200, 100:200] = True
    with pytest.raises(ScaleError):
        CardAnchor().meters_per_unit(reconstruction, {"top": ViewMasks(foods={}, card=square)})
    with pytest.raises(ScaleError):
        CardAnchor().meters_per_unit(reconstruction, {"top": ViewMasks(foods={})})


def test_rig_anchor_uses_the_camera_ring_when_side_views_exist():
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    views = [_view("top", np.array([0.0, 0.0, 5.0]))]
    views += [
        _view(f"s{i}", np.array([2 * np.cos(a), 2 * np.sin(a), 1.0])) for i, a in enumerate(angles)
    ]
    anchor = RigAnchor(side_radius_m=0.3, border_depth_m=0.41)
    assert anchor.meters_per_unit(Reconstruction(tuple(views)), {}) == pytest.approx(0.15)


def test_rig_anchor_uses_the_background_for_the_top_view_alone():
    reconstruction, _, _ = top_down_scene(units_per_meter=2.0)
    anchor = RigAnchor(side_radius_m=0.3, border_depth_m=0.4)
    assert anchor.meters_per_unit(reconstruction, {}) == pytest.approx(0.5, rel=0.01)


def test_model_metric_anchor_needs_a_metric_model():
    relative = Reconstruction((_view("top", np.zeros(3)),), is_metric=False)
    metric = Reconstruction((_view("top", np.zeros(3)),), is_metric=True)
    with pytest.raises(ScaleError):
        ModelMetricAnchor().meters_per_unit(relative, {})
    assert ModelMetricAnchor(correction=1.1).meters_per_unit(metric, {}) == pytest.approx(1.1)
