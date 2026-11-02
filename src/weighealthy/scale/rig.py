"""Scale from the fixed Nutrition5k Rig, calibrated once against the depth sensor.

Side cameras travel on the same rings for every Dish, so the size of their path gives the scale.
With the Top-down View alone, the fixed distance to the background of the Rig gives it instead.
Both constants are measured on training Dishes by `weighealthy benchmark reconstruction`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from weighealthy.domain import Reconstruction, ViewMasks

TOP_VIEW_ID = "top"
BORDER_FRACTION = 0.08


class RigAnchor:
    def __init__(self, side_radius_m: float, border_depth_m: float) -> None:
        self._side_radius_m = side_radius_m
        self._border_depth_m = border_depth_m

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        side_centers = [
            view.world_from_camera[:3, 3]
            for view in reconstruction.views
            if view.view_id != TOP_VIEW_ID
        ]
        if side_centers:
            centers = np.stack(side_centers)
            radius = np.linalg.norm(centers - centers.mean(axis=0), axis=1).mean()
            return self._side_radius_m / float(radius)

        depth = reconstruction.view(TOP_VIEW_ID).depth
        strip = max(1, int(BORDER_FRACTION * depth.shape[1]))
        border = np.concatenate([depth[:, :strip], depth[:, -strip:]], axis=1)
        return self._border_depth_m / float(np.median(border))
