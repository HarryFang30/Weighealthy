import numpy as np
import pytest

from synthetic import top_down_scene
from weighealthy.domain import ReconstructedView, Reconstruction, View, ViewKind, ViewMasks
from weighealthy.reconstruction.geometry import from_depth_maps
from weighealthy.scale import (
    CameraHeightAnchor,
    CardAnchor,
    FallbackAnchor,
    ModelMetricAnchor,
    RigAnchor,
    ScaleError,
)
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


def test_rig_anchor_returns_its_calibrated_factor():
    reconstruction, _, _ = top_down_scene()
    assert RigAnchor(meters_per_unit=0.35).meters_per_unit(reconstruction, {}) == 0.35


def test_model_metric_anchor_needs_a_metric_model():
    relative = Reconstruction((_view("top", np.zeros(3)),), is_metric=False)
    metric = Reconstruction((_view("top", np.zeros(3)),), is_metric=True)
    with pytest.raises(ScaleError):
        ModelMetricAnchor().meters_per_unit(relative, {})
    assert ModelMetricAnchor(correction=1.1).meters_per_unit(metric, {}) == pytest.approx(1.1)


def test_fallback_anchor_prefers_the_card_and_uses_metric_scale_without_one():
    anchor = FallbackAnchor(CardAnchor(), ModelMetricAnchor())
    with_card, masks = _card_scene(units_per_meter=2.5)
    assert anchor.meters_per_unit(with_card, masks) == pytest.approx(0.4, rel=0.02)

    metric = Reconstruction((_view("top", np.zeros(3)),), is_metric=True)
    assert anchor.meters_per_unit(metric, {"top": ViewMasks(foods={})}) == 1.0


def test_fallback_anchor_reports_both_failures():
    anchor = FallbackAnchor(CardAnchor(), ModelMetricAnchor())
    relative = Reconstruction((_view("top", np.zeros(3)),), is_metric=False)
    with pytest.raises(ScaleError, match="card.*metric"):
        anchor.meters_per_unit(relative, {"top": ViewMasks(foods={})})


def test_camera_height_anchor_scales_the_table_distance_to_the_known_height():
    # The table lies 0.40 m below the camera, which the Reconstruction stores as 0.80 units.
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    assert CameraHeightAnchor(0.40).meters_per_unit(reconstruction, masks) == pytest.approx(0.5)


def test_camera_height_anchor_needs_the_table_in_view():
    reconstruction, masks, _ = top_down_scene()
    everywhere = np.ones(reconstruction.views[0].depth.shape, dtype=bool)
    covered = {"top": ViewMasks(foods=masks["top"].foods, vessel=everywhere)}
    with pytest.raises(ScaleError, match="table"):
        CameraHeightAnchor(0.5).meters_per_unit(reconstruction, covered)
