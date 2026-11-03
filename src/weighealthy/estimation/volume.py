"""Integrate Food Volume as height above the Support Surface over a grid.

Each grid column first goes to the Food Item seen highest in it. A Food Item that rests on
another then keeps only the part of its columns above the other's surface. That surface is
continued underneath from where the lower food shows around it, and lowered wherever a side View
sees the upper food reach further down.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from weighealthy.estimation.support import SupportSurface

CELL_SIZE_M = 0.002
TOP_PERCENTILE = 0.9
BOTTOM_PERCENTILE = 0.1
MIN_POINTS_PER_CELL = 2
MAX_FOOD_HEIGHT_M = 0.2
CLOSING_CELLS = 3
MILLILITERS_PER_CUBIC_METER = 1e6
# A Food Item rests on another when that one fills most of a 1 cm ring around it.
RING_M = 0.01
MIN_BASE_SHARE = 0.5
MIN_RING_CELLS = 20
MIN_LAYER_M = 0.002


@dataclass(frozen=True)
class _CellHeights:
    """Per-cell heights of one Food Item's points; NaN where it has too few points."""

    top: np.ndarray
    bottom: np.ndarray
    filled: np.ndarray  # top with small gaps closed


def integrate_food_volumes(
    local_foods: Mapping[str, np.ndarray],
    surface: SupportSurface,
    cell_size_m: float = CELL_SIZE_M,
    layers: bool = True,
) -> dict[str, float]:
    """Return Food Volume in ml per Food Item from points in the DishFrame.

    Without layers, every column belongs entirely to the Food Item seen highest in it.
    """
    names = [name for name, points in local_foods.items() if len(points)]
    volumes = {name: 0.0 for name in local_foods}
    if not names:
        return volumes

    # A margin of empty cells, so a ring around food at the edge also covers the bare Vessel.
    ring_cells = max(1, round(RING_M / cell_size_m))
    all_points = np.concatenate([local_foods[name] for name in names])
    origin = all_points[:, :2].min(axis=0) - ring_cells * cell_size_m
    extent = (all_points[:, :2].max(axis=0) - origin) / cell_size_m
    shape = tuple(extent.astype(int) + 1 + ring_cells)

    heights = [_cell_heights(local_foods[name], origin, shape, cell_size_m) for name in names]
    observed = np.stack([cells.top for cells in heights])
    filled = np.stack([cells.filled for cells in heights])

    # A food seen in a column outranks a neighbor's gap filled across it.
    tops = np.where(np.isfinite(observed).any(axis=0), observed, filled)
    covered = np.isfinite(tops).any(axis=0)
    winner = np.argmax(np.nan_to_num(tops, nan=-np.inf), axis=0)
    top = np.take_along_axis(tops, winner[None], axis=0)[0]

    rows, columns = np.indices(shape)
    support = surface.height_at(
        origin[0] + (rows + 0.5) * cell_size_m, origin[1] + (columns + 0.5) * cell_size_m
    )
    height = np.where(covered, np.clip(np.nan_to_num(top - support), 0, MAX_FOOD_HEIGHT_M), 0.0)

    # The part of each column that belongs to a food underneath, and which food that is.
    below = np.zeros(shape)
    below_owner = np.full(shape, -1)
    if layers:
        for index in range(len(names)):
            region = covered & (winner == index)
            layer = _layer_below(
                index, region, winner, covered, top, heights[index].bottom, ring_cells
            )
            if layer is None:
                continue
            base, base_surface = layer
            below[region] = np.clip(base_surface - support, 0, height)[region]
            below_owner[region] = base

    cell_volume = cell_size_m**2 * MILLILITERS_PER_CUBIC_METER
    for index, name in enumerate(names):
        upper = covered & (winner == index)
        own = (height - below)[upper].sum() + below[below_owner == index].sum()
        volumes[name] = float(own * cell_volume)
    return volumes


def _layer_below(
    index: int,
    region: np.ndarray,
    winner: np.ndarray,
    covered: np.ndarray,
    top: np.ndarray,
    bottom: np.ndarray,
    ring_cells: int,
) -> tuple[int, np.ndarray] | None:
    """Find the food this region rests on and continue that food's surface under it.

    Returns the lower food's index and its surface height per cell, or None when the region
    rests on the Vessel.
    """
    if not region.any():
        return None
    ring = ndimage.binary_dilation(region, iterations=ring_cells) & ~region
    owners = winner[ring & covered]
    if not len(owners):
        return None
    counts = np.bincount(owners, minlength=index + 1)
    counts[index] = 0
    base = int(np.argmax(counts))
    if counts[base] < max(MIN_RING_CELLS, MIN_BASE_SHARE * ring.sum()):
        return None

    base_ring = ring & covered & (winner == base)
    meeting = region & ndimage.binary_dilation(base_ring)
    if not meeting.any() or np.median(top[meeting]) <= np.median(top[base_ring]):
        return None

    # A plane through the lower food's visible surface around the region continues it beneath.
    ring_rows, ring_columns = np.nonzero(base_ring)
    design = np.column_stack([ring_rows, ring_columns, np.ones(len(ring_rows))])
    coefficients, *_ = np.linalg.lstsq(design, top[base_ring], rcond=None)
    rows, columns = np.indices(top.shape)
    continued = coefficients[0] * rows + coefficients[1] * columns + coefficients[2]
    # Where a side View sees the upper food lower down, the surface beneath must be lower too.
    continued = np.fmin(continued, bottom)
    return base, np.minimum(continued, top - MIN_LAYER_M)


def _cell_heights(
    points: np.ndarray, origin: np.ndarray, shape: tuple[int, int], cell_size_m: float
) -> _CellHeights:
    """Robust top and bottom heights per cell, and the top with small gaps closed."""
    cells = ((points[:, :2] - origin) / cell_size_m).astype(int)
    flat = np.ravel_multi_index((cells[:, 0], cells[:, 1]), shape)
    order = np.lexsort((points[:, 2], flat))
    sorted_cells, sorted_heights = flat[order], points[order, 2]

    starts = np.flatnonzero(np.r_[True, np.diff(sorted_cells) != 0])
    counts = np.diff(np.r_[starts, len(flat)])
    enough = counts >= MIN_POINTS_PER_CELL
    occupied = sorted_cells[starts[enough]]

    def percentile_map(share: float) -> np.ndarray:
        values = sorted_heights[starts + ((counts - 1) * share).astype(int)]
        surface = np.full(shape, np.nan)
        surface.ravel()[occupied] = values[enough]
        return surface

    top, bottom = percentile_map(TOP_PERCENTILE), percentile_map(BOTTOM_PERCENTILE)
    observed = np.isfinite(top)
    if not observed.any():
        return _CellHeights(top, bottom, top)
    footprint = ndimage.binary_closing(observed, iterations=CLOSING_CELLS) | observed
    nearest = ndimage.distance_transform_edt(~observed, return_distances=False, return_indices=True)
    return _CellHeights(top, bottom, np.where(footprint, top[tuple(nearest)], np.nan))
