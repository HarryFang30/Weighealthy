"""Synthetic Dishes with known geometry, shared by the tests."""

from __future__ import annotations

import numpy as np

from weighealthy.domain import Reconstruction, View, ViewKind, ViewMasks
from weighealthy.reconstruction.geometry import from_depth_maps

WIDTH, HEIGHT = 400, 300
FOCAL_PX = 400.0
PLATE_DEPTH_M = 0.35


def top_down_scene(
    food_height_m: float = 0.03,
    units_per_meter: float = 1.0,
    plate_tilt: float = 0.0,
) -> tuple[Reconstruction, dict[str, ViewMasks], float]:
    """A plate with one rectangular food, seen from above.

    Returns the Reconstruction, its masks, and the true Food Volume in ml.
    """
    columns, rows = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    depth = np.full((HEIGHT, WIDTH), PLATE_DEPTH_M + 0.05, dtype=np.float64)

    vessel = np.zeros((HEIGHT, WIDTH), dtype=bool)
    vessel[30:270, 60:340] = True
    depth[vessel] = PLATE_DEPTH_M + plate_tilt * (columns[vessel] - WIDTH / 2) / FOCAL_PX

    food = np.zeros((HEIGHT, WIDTH), dtype=bool)
    food[110:190, 150:250] = True
    depth[food] -= food_height_m

    # Pixel footprint at the food's top surface, which is what the mask covers.
    top_depth = PLATE_DEPTH_M - food_height_m
    area_m2 = food.sum() * (top_depth / FOCAL_PX) ** 2
    true_volume_ml = area_m2 * food_height_m * 1e6

    intrinsics = np.array([[FOCAL_PX, 0, WIDTH / 2], [0, FOCAL_PX, HEIGHT / 2], [0, 0, 1]])
    reconstruction = from_depth_maps(
        [View("top", "top.png", ViewKind.TOP_DOWN)],
        crop_boxes=[(0, 0, WIDTH, HEIGHT)],
        depth=(depth * units_per_meter)[None],
        confidence=np.ones((1, HEIGHT, WIDTH)),
        camera_from_world=np.eye(4)[:3][None],
        intrinsics=intrinsics[None],
    )
    masks = {"top": ViewMasks(foods={"rice": food}, vessel=vessel)}
    return reconstruction, masks, true_volume_ml
