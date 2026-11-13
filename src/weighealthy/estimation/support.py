"""Find the Vessel's orientation and the Support Surface that food rests on.

Most of a plate's visible surface lies on one plane, but that plane can be a raised rim held
above the floor the food rests on, so the support drops to the floor seen next to the food.
Where most of the surface is not flat, as inside a bowl, a quadratic surface follows the curve
under the food. It stops at the lowest point seen, since continuing the curve below it
over-counted food in bowls on Nutrition5k.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from weighealthy.domain import DishError
from weighealthy.reconstruction.geometry import MAD_TO_SIGMA

MIN_FRAME_POINTS = 100
PLANE_TOLERANCE_M = 0.004
PLANE_ITERATIONS = 300
MAX_FIT_POINTS = 50_000
MIN_SURFACE_POINTS = 200
FLAT_SHARE = 0.5
TRIM_ROUNDS = 3
TRIM_DEVIATIONS = 2.5
FOOD_BOTTOM_PERCENTILE = 2
FLOOR_RADIUS_M = 0.02
FLOOR_PERCENTILE = 5
MIN_FLOOR_POINTS = 50
MAX_TREE_POINTS = 20_000


@dataclass(frozen=True)
class DishFrame:
    """A coordinate frame with z pointing out of the Vessel toward the cameras."""

    origin: np.ndarray
    axes: np.ndarray  # rows are the x, y and z axes

    def to_local(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.axes.T


@dataclass(frozen=True)
class SupportSurface:
    """Height z = f(x, y) of the surface under the food, in the DishFrame."""

    coefficients: np.ndarray  # terms: 1, x, y, x*x, x*y, y*y
    lowest: float
    highest: float

    def height_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        height = _quadratic_terms(x, y) @ self.coefficients
        return np.clip(height, self.lowest, self.highest)


def fit_dish_frame(support: np.ndarray, camera_centers: np.ndarray, seed: int = 0) -> DishFrame:
    """Fit the dominant plane through the support points with RANSAC."""
    if len(support) < MIN_FRAME_POINTS:
        raise DishError("Too few points around the food to find the Vessel's orientation.")

    rng = np.random.default_rng(seed)
    if len(support) > MAX_FIT_POINTS:
        support = support[rng.choice(len(support), MAX_FIT_POINTS, replace=False)]

    best = np.zeros(len(support), dtype=bool)
    for _ in range(PLANE_ITERATIONS):
        a, b, c = support[rng.choice(len(support), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        inliers = np.abs((support - a) @ (normal / length)) < PLANE_TOLERANCE_M
        if inliers.sum() > best.sum():
            best = inliers

    origin = support[best].mean(axis=0)
    _, _, axes = np.linalg.svd(support[best] - origin, full_matrices=False)
    if (camera_centers.mean(axis=0) - origin) @ axes[2] < 0:
        axes = np.stack([axes[0], -axes[1], -axes[2]])
    return DishFrame(origin=origin, axes=axes)


def fit_support_surface(
    local_support: np.ndarray, local_foods: Iterable[np.ndarray] = ()
) -> SupportSurface:
    """Fit the plane z = 0, lowered to the floor beside the food, when most points lie on it.

    Otherwise fit a trimmed quadratic surface that stays within the heights it was fitted on.
    """
    x, y, z = local_support.T
    on_plane = np.abs(z) < PLANE_TOLERANCE_M
    if len(z) < MIN_SURFACE_POINTS or on_plane.mean() >= FLAT_SHARE:
        floor = min(0.0, _floor_beside_food(local_support, local_foods))
        return SupportSurface(np.r_[floor, np.zeros(5)], floor, floor)

    design = _quadratic_terms(x, y)
    keep = np.ones(len(z), dtype=bool)
    for _ in range(TRIM_ROUNDS):
        coefficients, *_ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        residuals = z - design @ coefficients
        spread = np.median(np.abs(residuals[keep])) * MAD_TO_SIGMA
        keep = np.abs(residuals) <= TRIM_DEVIATIONS * max(spread, 1e-4)
    return SupportSurface(coefficients, float(z[keep].min()), float(z[keep].max()))


def settle_under_food(surface: SupportSurface, local_foods: Iterable[np.ndarray]) -> SupportSurface:
    """Lower the surface when food lies below it, as when only a Vessel's rim is visible."""
    points = np.concatenate(list(local_foods))
    if not len(points):
        return surface
    residuals = points[:, 2] - surface.height_at(points[:, 0], points[:, 1])
    offset = np.percentile(residuals, FOOD_BOTTOM_PERCENTILE)
    if offset >= -PLANE_TOLERANCE_M:
        return surface
    coefficients = surface.coefficients.copy()
    coefficients[0] += offset
    return SupportSurface(
        coefficients, float(surface.lowest + offset), float(surface.highest + offset)
    )


def _floor_beside_food(local_support: np.ndarray, local_foods: Iterable[np.ndarray]) -> float:
    """Height of the lowest Vessel points within a few centimeters of the food, or 0 if unseen.

    Staying near the food leaves out a Vessel's outer side, which side Views can see.
    """
    parts = [points[:, :2] for points in local_foods if len(points)]
    if not parts:
        return 0.0
    food = np.concatenate(parts)
    tree = cKDTree(food[:: max(1, len(food) // MAX_TREE_POINTS)])
    distance, _ = tree.query(local_support[:, :2], distance_upper_bound=FLOOR_RADIUS_M)
    beside = local_support[np.isfinite(distance), 2]
    if len(beside) < MIN_FLOOR_POINTS:
        return 0.0
    return float(np.percentile(beside, FLOOR_PERCENTILE))


def _quadratic_terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
