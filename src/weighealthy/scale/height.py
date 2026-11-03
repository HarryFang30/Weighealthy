"""Scale from cameras mounted at a known height above the table, as in a fixed capture rig.

The table is what lies clear of the food and the Vessel. Its plane is fitted, and the cameras'
median distance from it is set to the known height.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from weighealthy.domain import DishError, Reconstruction, ViewMasks
from weighealthy.estimation.support import fit_dish_frame
from weighealthy.reconstruction.geometry import resample_to_view
from weighealthy.scale.base import ScaleError

CLEARANCE_PIXELS = 10
CONFIDENCE_QUANTILE = 0.5
MIN_TABLE_POINTS = 1000


class CameraHeightAnchor:
    def __init__(self, height_m: float) -> None:
        self._height_m = height_m

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        table = np.concatenate(
            [_table_points(view, masks[view.view_id]) for view in reconstruction.views]
        )
        if len(table) < MIN_TABLE_POINTS:
            raise ScaleError("Too little of the table is visible to measure the camera height.")
        try:
            frame = fit_dish_frame(table, reconstruction.camera_centers)
        except DishError as error:
            raise ScaleError(f"Could not fit the table plane: {error}") from error
        heights = (reconstruction.camera_centers - frame.origin) @ frame.axes[2]
        return self._height_m / float(np.median(heights))


def _table_points(view, view_masks: ViewMasks) -> np.ndarray:
    covered = np.zeros(view.depth.shape, dtype=bool)
    for mask in [*view_masks.foods.values(), view_masks.vessel]:
        if mask is not None:
            covered |= resample_to_view(mask, view)
    clear = ~ndimage.binary_dilation(covered, iterations=CLEARANCE_PIXELS)
    reliable = (view.confidence >= np.quantile(view.confidence, CONFIDENCE_QUANTILE)) & (
        view.confidence > 0
    )
    return view.points[clear & reliable]
