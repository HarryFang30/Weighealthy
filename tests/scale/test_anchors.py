import cv2
import numpy as np
import pytest
from scipy import ndimage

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
from weighealthy.scale.card import CARD_LENGTH_M, CARD_WIDTH_M, card_corners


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


CORNER_RADIUS_M = 0.00318


def _rotation(tilt: float, spin: float) -> np.ndarray:
    lean = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    turn = np.array([[np.cos(spin), -np.sin(spin), 0], [np.sin(spin), np.cos(spin), 0], [0, 0, 1]])
    return lean @ turn


def _card_outline(steps: int = 24) -> np.ndarray:
    """A card's rounded outline in its own plane, in meters, centered on the origin."""
    half_long, half_short, r = CARD_LENGTH_M / 2, CARD_WIDTH_M / 2, CORNER_RADIUS_M
    points = []
    for sign_x, sign_y, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        center = np.array([sign_x * (half_long - r), sign_y * (half_short - r)])
        for angle in np.deg2rad(np.linspace(start, start + 90, steps)):
            points.append(center + r * np.array([np.cos(angle), np.sin(angle)]))
    return np.array(points)


def _perspective_card_scene(
    units_per_meter: float, tilt: float = 0.0, spin: float = 0.0, grown_px: int = 0, shrink: int = 1
) -> tuple[Reconstruction, dict[str, ViewMasks]]:
    """A card lying on a plane 0.3 m from the camera, which may lean and turn.

    The mask is drawn at 640 by 480; the Reconstruction's grid can be coarser by `shrink`.
    """
    width, height, focal = 640, 480, 800.0
    rotation = _rotation(tilt, spin)
    center = np.array([0.01, -0.005, 0.3])
    normal = rotation @ np.array([0.0, 0.0, 1.0])

    outline = _card_outline()
    world = np.column_stack([outline, np.zeros(len(outline))]) @ rotation.T + center
    pixels = focal * world[:, :2] / world[:, 2:3] + [width / 2, height / 2]
    card = np.zeros((height, width), dtype=np.uint8)
    # fillPoly reads pixel indices, whose centers sit half a pixel inside continuous coordinates.
    cv2.fillPoly(card, [np.round((pixels - 0.5) * 256).astype(np.int32)], 1, shift=8)
    card = card.astype(bool)
    if grown_px:
        card = ndimage.binary_dilation(card, iterations=grown_px)

    map_width, map_height, map_focal = width // shrink, height // shrink, focal / shrink
    columns, rows = np.meshgrid(np.arange(map_width), np.arange(map_height))
    # A grid pixel's center sits at shrink * (index + 0.5) in the image's continuous coordinates.
    cx, cy = map_width / 2 - 0.5, map_height / 2 - 0.5
    rays = np.stack(
        [(columns - cx) / map_focal, (rows - cy) / map_focal, np.ones(columns.shape)], axis=-1
    )
    depth = (normal @ center) / (rays @ normal)
    intrinsics = np.array([[map_focal, 0, cx], [0, map_focal, cy], [0, 0, 1]])
    reconstruction = from_depth_maps(
        [View("top", "top.png", ViewKind.TOP_DOWN)],
        crop_boxes=[(0, 0, width, height)],
        depth=(depth * units_per_meter)[None],
        confidence=np.ones((1, map_height, map_width)),
        camera_from_world=np.eye(4)[:3][None],
        intrinsics=intrinsics[None],
    )
    return reconstruction, {"top": ViewMasks(foods={}, card=card)}


def test_card_corners_land_on_a_square_cornered_card():
    reconstruction, masks = _perspective_card_scene(1.0)
    corners = card_corners(masks["top"].card)
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    long_px, short_px = 800 * CARD_LENGTH_M / 0.3, 800 * CARD_WIDTH_M / 0.3
    # Rasterizing the card can add a pixel to its width, which the corners then follow.
    assert sorted(sides) == pytest.approx([short_px, short_px, long_px, long_px], abs=1.2)


@pytest.mark.parametrize(
    ("tilt", "spin", "grown_px", "shrink", "tolerance"),
    [
        (0.0, 0.0, 0, 1, 0.01),
        (0.7, 0.45, 0, 1, 0.01),
        (0.7, 0.45, 1, 1, 0.02),
        (0.5, -0.3, 0, 2, 0.01),
    ],
)
def test_card_anchor_recovers_the_scale_of_a_leaning_card(tilt, spin, grown_px, shrink, tolerance):
    reconstruction, masks = _perspective_card_scene(2.5, tilt, spin, grown_px, shrink)
    measured = CardAnchor().meters_per_unit(reconstruction, masks)
    assert measured == pytest.approx(0.4, rel=tolerance)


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


def test_card_anchor_rejects_a_wrong_shape_a_cut_off_card_and_a_missing_card():
    reconstruction, masks = _card_scene(units_per_meter=1.0)
    square = np.zeros((300, 400), dtype=bool)
    square[100:200, 100:200] = True
    with pytest.raises(ScaleError):
        CardAnchor().meters_per_unit(reconstruction, {"top": ViewMasks(foods={}, card=square)})
    at_the_edge = np.roll(masks["top"].card, -100, axis=1)
    with pytest.raises(ScaleError):
        CardAnchor().meters_per_unit(reconstruction, {"top": ViewMasks(foods={}, card=at_the_edge)})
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
