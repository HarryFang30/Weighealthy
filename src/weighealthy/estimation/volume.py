"""Integrate Food Volume as height above the Support Surface over a grid."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from weighealthy.estimation.support import SupportSurface

CELL_SIZE_M = 0.002
TOP_PERCENTILE = 0.9
MIN_POINTS_PER_CELL = 2
MAX_FOOD_HEIGHT_M = 0.2
CLOSING_CELLS = 3
MILLILITERS_PER_CUBIC_METER = 1e6


def integrate_food_volumes(
    local_foods: Mapping[str, np.ndarray],
    surface: SupportSurface,
    cell_size_m: float = CELL_SIZE_M,
) -> dict[str, float]:
    """Return Food Volume in ml per Food Item from points in the DishFrame.

    Each grid column belongs to the Food Item seen highest in it, because food beneath it is
    hidden from every View.
    """
    names = [name for name, points in local_foods.items() if len(points)]
    volumes = {name: 0.0 for name in local_foods}
    if not names:
        return volumes

    all_points = np.concatenate([local_foods[name] for name in names])
    origin = all_points[:, :2].min(axis=0)
    shape = tuple(((all_points[:, :2].max(axis=0) - origin) / cell_size_m).astype(int) + 1)

    tops = np.stack([_top_surface(local_foods[name], origin, shape, cell_size_m) for name in names])
    covered = np.isfinite(tops).any(axis=0)
    winner = np.argmax(np.nan_to_num(tops, nan=-np.inf), axis=0)
    top = np.take_along_axis(tops, winner[None], axis=0)[0]

    rows, columns = np.indices(shape)
    support = surface.height_at(
        origin[0] + (rows + 0.5) * cell_size_m, origin[1] + (columns + 0.5) * cell_size_m
    )
    height = np.clip(np.nan_to_num(top - support), 0, MAX_FOOD_HEIGHT_M)
    cell_volume = cell_size_m**2 * MILLILITERS_PER_CUBIC_METER
    for index, name in enumerate(names):
        volumes[name] = float(height[covered & (winner == index)].sum() * cell_volume)
    return volumes


def _top_surface(
    points: np.ndarray, origin: np.ndarray, shape: tuple[int, int], cell_size_m: float
) -> np.ndarray:
    """Return a robust top height per cell, filling small gaps; NaN where there is no food."""
    cells = ((points[:, :2] - origin) / cell_size_m).astype(int)
    flat = np.ravel_multi_index((cells[:, 0], cells[:, 1]), shape)
    order = np.lexsort((points[:, 2], flat))
    sorted_cells, sorted_heights = flat[order], points[order, 2]

    starts = np.flatnonzero(np.r_[True, np.diff(sorted_cells) != 0])
    counts = np.diff(np.r_[starts, len(flat)])
    tops = sorted_heights[starts + ((counts - 1) * TOP_PERCENTILE).astype(int)]

    surface = np.full(shape, np.nan)
    enough = counts >= MIN_POINTS_PER_CELL
    surface.ravel()[sorted_cells[starts[enough]]] = tops[enough]

    observed = np.isfinite(surface)
    footprint = ndimage.binary_closing(observed, iterations=CLOSING_CELLS)
    footprint = ndimage.binary_fill_holes(footprint | observed)
    if observed.any():
        nearest = ndimage.distance_transform_edt(
            ~observed, return_distances=False, return_indices=True
        )
        filled = surface[tuple(nearest)]
        surface = np.where(footprint, filled, np.nan)
    return surface
