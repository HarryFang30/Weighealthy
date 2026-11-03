"""Gather labeled 3D points in meters from a Reconstruction and its masks.

Food and Vessel are measured on the Top-down View's points when the View Set has one. Side Views
still shape the Reconstruction, but their own points widen and raise the food: once the scale is
true, they made Food Volume about 1.5 times the depth sensor's. See docs/adr/0012.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from weighealthy.domain import Reconstruction, ViewMasks
from weighealthy.reconstruction.geometry import resample_to_view

CONFIDENCE_QUANTILE = 0.25
BOUNDARY_PIXELS = 2
MIN_VESSEL_POINTS = 500


@dataclass(frozen=True)
class DishPoints:
    foods: dict[str, np.ndarray]
    support: np.ndarray  # visible Vessel surface, or the surroundings when no Vessel was found
    camera_centers: np.ndarray


def collect_points(
    reconstruction: Reconstruction,
    masks: Mapping[str, ViewMasks],
    meters_per_unit: float,
    confidence_quantile: float = CONFIDENCE_QUANTILE,
    measured_views: Collection[str] | None = None,
) -> DishPoints:
    """Collect points from the Views named in measured_views, or from every View when None."""
    foods: dict[str, list[np.ndarray]] = defaultdict(list)
    vessel: list[np.ndarray] = []
    surroundings: list[np.ndarray] = []

    for view in reconstruction.views:
        if measured_views is not None and view.view_id not in measured_views:
            continue
        view_masks = masks[view.view_id]
        # Zero confidence marks a pixel with no reading, as from a depth sensor.
        reliable = (view.confidence >= np.quantile(view.confidence, confidence_quantile)) & (
            view.confidence > 0
        )
        any_food = np.zeros(view.depth.shape, dtype=bool)
        for name, mask in view_masks.foods.items():
            food = resample_to_view(mask, view)
            any_food |= food
            foods[name].append(view.points[food & reliable])

        clear = ~ndimage.binary_dilation(any_food, iterations=BOUNDARY_PIXELS)
        surroundings.append(view.points[clear & reliable])
        if view_masks.vessel is not None:
            inside = ndimage.binary_erosion(
                resample_to_view(view_masks.vessel, view), iterations=BOUNDARY_PIXELS
            )
            vessel.append(view.points[inside & clear & reliable])

    vessel_points = np.concatenate(vessel) if vessel else np.empty((0, 3))
    support = (
        vessel_points if len(vessel_points) >= MIN_VESSEL_POINTS else np.concatenate(surroundings)
    )
    return DishPoints(
        foods={name: np.concatenate(parts) * meters_per_unit for name, parts in foods.items()},
        support=support * meters_per_unit,
        camera_centers=reconstruction.camera_centers * meters_per_unit,
    )
