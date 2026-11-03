from dataclasses import replace

import numpy as np
import pytest

from synthetic import PLATE_DEPTH_M, top_down_scene
from weighealthy.domain import DishError, Reconstruction
from weighealthy.estimation.points import collect_points
from weighealthy.estimation.support import (
    SupportSurface,
    fit_dish_frame,
    fit_support_surface,
    settle_under_food,
)
from weighealthy.estimation.volume import integrate_food_volumes


def _grid(extent: float = 0.15, count: int = 200) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid(np.linspace(-extent, extent, count), np.linspace(-extent, extent, count))
    return x.ravel(), y.ravel()


def _estimate_volumes(reconstruction, masks, meters_per_unit: float) -> dict[str, float]:
    points = collect_points(reconstruction, masks, meters_per_unit)
    frame = fit_dish_frame(points.support, points.camera_centers)
    local = {name: frame.to_local(found) for name, found in points.foods.items()}
    surface = fit_support_surface(frame.to_local(points.support), local.values())
    return integrate_food_volumes(local, surface)


def test_dish_frame_needs_points_around_the_food():
    with pytest.raises(DishError):
        fit_dish_frame(np.empty((0, 3)), np.zeros((1, 3)))


def test_dish_frame_points_toward_the_cameras():
    x, y = _grid()
    plane = np.stack([x, y, 0.2 * x + 1.0], axis=1)
    frame = fit_dish_frame(plane, np.array([[0.0, 0.0, 3.0]]))
    assert frame.axes[2][2] > 0.9
    assert np.abs(frame.to_local(plane)[:, 2]).max() < 1e-6
    assert np.linalg.det(frame.axes) == pytest.approx(1.0)


def test_support_surface_ignores_a_raised_rim():
    x, y = _grid()
    rim = np.hypot(x, y) > 0.13
    z = np.where(rim, 0.02, 0.0)
    surface = fit_support_surface(np.stack([x, y, z], axis=1))
    assert surface.height_at(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-3)


def test_support_surface_follows_a_bowl_down_to_the_lowest_point_seen():
    x, y = _grid()
    bowl = 2.0 * (x**2 + y**2)
    visible = np.hypot(x, y) > 0.05
    points = np.stack([x, y, bowl], axis=1)[visible]
    surface = fit_support_surface(points)
    lowest_seen = 2.0 * 0.05**2
    assert surface.height_at(np.array([0.1]), np.array([0.0]))[0] == pytest.approx(0.02, abs=2e-3)
    assert surface.height_at(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(
        lowest_seen, abs=1e-3
    )


def _rimmed_plate(rim_share: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """A plate whose wide rim sits 1 cm above its floor, and food covering most of the floor.

    Returns the visible Vessel points and the food points, in a frame whose z = 0 is the rim.
    """
    x, y = _grid()
    radius = np.hypot(x, y)
    floor_edge = 0.15 * np.sqrt(1 - rim_share)
    floor = radius < floor_edge
    food = radius < floor_edge - 0.01
    vessel = np.stack([x, y, np.where(floor, -0.01, 0.0)], axis=1)[~food]
    return vessel, np.stack([x, y, np.full_like(x, 0.005)], axis=1)[food]


def test_support_surface_drops_to_the_floor_beside_the_food():
    vessel, food = _rimmed_plate()
    surface = fit_support_surface(vessel, [food])
    assert surface.height_at(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(-0.01, abs=1e-3)


def test_a_rim_far_from_the_food_does_not_count_as_floor():
    x, y = _grid()
    rim = np.hypot(x, y) > 0.13
    vessel = np.stack([x, y, np.where(rim, -0.02, 0.0)], axis=1)
    food = _box(-0.02, 0.02, -0.02, 0.02, 0.01)
    surface = fit_support_surface(vessel, [food])
    assert surface.height_at(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-3)


def _flat_surface():
    x, y = _grid()
    return fit_support_surface(np.stack([x, y, np.zeros_like(x)], axis=1))


def _box(x0: float, x1: float, y0: float, y1: float, height: float, step: float = 0.001):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, height)], axis=1)


def test_volume_of_a_box():
    volumes = integrate_food_volumes({"rice": _box(0, 0.1, 0, 0.1, 0.02)}, _flat_surface())
    assert volumes["rice"] == pytest.approx(200.0, rel=0.05)


def test_volume_fills_small_gaps_in_the_top_surface():
    box = _box(0, 0.1, 0, 0.1, 0.02)
    hole = (np.abs(box[:, 0] - 0.05) < 0.005) & (np.abs(box[:, 1] - 0.05) < 0.005)
    volumes = integrate_food_volumes({"rice": box[~hole]}, _flat_surface())
    assert volumes["rice"] == pytest.approx(200.0, rel=0.05)


def test_without_layers_columns_belong_to_the_highest_food():
    low = _box(0, 0.1, 0, 0.1, 0.01)
    high = _box(0.02, 0.08, 0.02, 0.08, 0.03)
    volumes = integrate_food_volumes({"rice": low, "egg": high}, _flat_surface(), layers=False)
    assert volumes["egg"] == pytest.approx(0.06 * 0.06 * 0.03 * 1e6, rel=0.07)
    assert volumes["rice"] == pytest.approx((0.01 - 0.0036) * 0.01 * 1e6, rel=0.1)


def test_a_food_resting_on_another_keeps_only_the_part_above_it():
    rice = _box(0, 0.1, 0, 0.1, 0.01)
    egg = _box(0.02, 0.08, 0.02, 0.08, 0.03)
    volumes = integrate_food_volumes({"rice": rice, "egg": egg}, _flat_surface())
    assert volumes["egg"] == pytest.approx(0.06 * 0.06 * 0.02 * 1e6, rel=0.1)
    assert volumes["rice"] == pytest.approx(0.1 * 0.1 * 0.01 * 1e6, rel=0.1)


def test_a_thin_topping_is_counted_as_a_thin_layer():
    pasta = _box(0, 0.1, 0, 0.1, 0.03)
    cheese = _box(0.03, 0.07, 0.03, 0.07, 0.033)
    volumes = integrate_food_volumes({"pasta": pasta, "cheese": cheese}, _flat_surface())
    assert volumes["cheese"] == pytest.approx(0.04 * 0.04 * 0.003 * 1e6, rel=0.25)
    assert volumes["pasta"] == pytest.approx(0.1 * 0.1 * 0.03 * 1e6, rel=0.05)


def test_foods_side_by_side_on_the_plate_keep_their_columns():
    rice = _box(0, 0.05, 0, 0.1, 0.02)
    chicken = _box(0.05, 0.1, 0, 0.1, 0.03)
    volumes = integrate_food_volumes({"rice": rice, "chicken": chicken}, _flat_surface())
    assert volumes["chicken"] == pytest.approx(0.05 * 0.1 * 0.03 * 1e6, rel=0.07)


def test_a_side_view_of_the_upper_food_lowers_the_surface_beneath_it():
    rice = _box(0, 0.1, 0, 0.1, 0.01)
    egg = _box(0.02, 0.08, 0.02, 0.08, 0.03)
    # Points on the egg's sides, as side Views see them, reaching down to the plate.
    sides = np.concatenate([_box(0.02, 0.08, 0.02, 0.022, h) for h in np.arange(0.0, 0.03, 0.002)])
    seen_from_above = integrate_food_volumes({"rice": rice, "egg": egg}, _flat_surface())
    with_sides = integrate_food_volumes(
        {"rice": rice, "egg": np.concatenate([egg, sides])}, _flat_surface()
    )
    assert with_sides["egg"] > seen_from_above["egg"]
    assert with_sides["rice"] < seen_from_above["rice"]


def test_food_seen_in_a_column_outranks_a_neighbors_filled_gap():
    lettuce = _box(0, 0.1, 0, 0.1, 0.04)
    gap = (np.abs(lettuce[:, 0] - 0.05) < 0.005) & (np.abs(lettuce[:, 1] - 0.05) < 0.005)
    cucumber = _box(0.046, 0.054, 0.046, 0.054, 0.02)
    volumes = integrate_food_volumes(
        {"lettuce": lettuce[~gap], "cucumber": cucumber}, _flat_surface()
    )
    assert volumes["cucumber"] == pytest.approx(0.008 * 0.008 * 0.02 * 1e6, rel=0.5)


def test_a_ring_of_food_does_not_fill_the_empty_center():
    ring = _box(0, 0.1, 0, 0.1, 0.02)
    outer = np.maximum(np.abs(ring[:, 0] - 0.05), np.abs(ring[:, 1] - 0.05)) > 0.035
    volumes = integrate_food_volumes({"tomato": ring[outer]}, _flat_surface())
    expected = (0.01 - 0.07 * 0.07) * 0.02 * 1e6
    assert volumes["tomato"] == pytest.approx(expected, rel=0.1)


def test_surface_settles_under_food_below_a_visible_rim():
    surface = SupportSurface(np.zeros(6), 0.0, 0.0)
    food = _box(0, 0.1, 0, 0.1, -0.015)
    settled = settle_under_food(surface, [food])
    assert settled.height_at(np.array([0.05]), np.array([0.05]))[0] == pytest.approx(-0.015)


def test_surface_stays_when_food_rests_on_it():
    surface = SupportSurface(np.zeros(6), 0.0, 0.0)
    assert settle_under_food(surface, [_box(0, 0.1, 0, 0.1, 0.02)]) is surface


def test_food_without_points_has_no_volume():
    volumes = integrate_food_volumes({"rice": np.empty((0, 3))}, _flat_surface())
    assert volumes == {"rice": 0.0}


def test_collect_points_keeps_only_confident_points():
    reconstruction, masks, _ = top_down_scene()
    view = reconstruction.views[0]
    confidence = np.tile(np.arange(view.depth.shape[1], dtype=float), (view.depth.shape[0], 1))
    scene = Reconstruction((replace(view, confidence=confidence),), reconstruction.is_metric)

    everything = collect_points(scene, masks, 1.0, confidence_quantile=0.0)
    confident = collect_points(scene, masks, 1.0, confidence_quantile=0.5)

    name = next(iter(masks["top"].foods))
    assert len(confident.foods[name]) == pytest.approx(len(everything.foods[name]) / 2, rel=0.05)


def test_collect_points_drops_pixels_without_a_reading():
    reconstruction, masks, _ = top_down_scene()
    view = reconstruction.views[0]
    confidence = np.ones_like(view.depth)
    confidence[:, : view.depth.shape[1] // 2] = 0
    scene = Reconstruction((replace(view, confidence=confidence),), reconstruction.is_metric)

    everything = collect_points(reconstruction, masks, 1.0, confidence_quantile=0.0)
    with_readings = collect_points(scene, masks, 1.0, confidence_quantile=0.0)

    assert len(with_readings.foods["rice"]) == pytest.approx(
        len(everything.foods["rice"]) / 2, rel=0.05
    )


def test_collect_points_applies_scale_and_excludes_food_from_support():
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    points = collect_points(reconstruction, masks, meters_per_unit=0.5)
    assert np.median(points.support[:, 2]) == pytest.approx(PLATE_DEPTH_M, rel=0.01)
    assert np.median(points.foods["rice"][:, 2]) == pytest.approx(PLATE_DEPTH_M - 0.03, rel=0.01)


@pytest.mark.parametrize("units_per_meter", [1.0, 3.0])
def test_end_to_end_recovers_food_volume(units_per_meter):
    reconstruction, masks, true_volume = top_down_scene(units_per_meter=units_per_meter)
    volumes = _estimate_volumes(reconstruction, masks, 1.0 / units_per_meter)
    assert volumes["rice"] == pytest.approx(true_volume, rel=0.08)


def test_end_to_end_on_a_tilted_plate():
    reconstruction, masks, true_volume = top_down_scene(plate_tilt=0.15)
    volumes = _estimate_volumes(reconstruction, masks, 1.0)
    assert volumes["rice"] == pytest.approx(true_volume, rel=0.1)
