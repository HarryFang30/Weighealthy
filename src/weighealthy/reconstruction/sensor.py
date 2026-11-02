"""Nutrition5k's overhead depth sensor in place of a reconstruction model, for diagnosis.

Running the pipeline on sensor depth shows how much accuracy better geometry could buy. Only the
Top-down View has sensor depth, so the Reconstruction holds that View alone. Pixels without a
reading get zero confidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from weighealthy.data.nutrition5k import SENSOR_FOCAL_PX, load_sensor_depth
from weighealthy.domain import DishError, ReconstructedView, Reconstruction, View, ViewKind
from weighealthy.reconstruction.geometry import unproject_depth

# Nutrition5k stores the depth image next to the Top-down View's color image.
DEPTH_FILENAME = "depth_raw.png"


class SensorDepthReconstructor:
    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        top = next((view for view in views if view.kind is ViewKind.TOP_DOWN), None)
        if top is None:
            raise DishError("Sensor depth exists only for the Top-down View.")
        depth = load_sensor_depth(Path(top.path).with_name(DEPTH_FILENAME))
        height, width = depth.shape
        intrinsics = np.array(
            [[SENSOR_FOCAL_PX, 0.0, width / 2], [0.0, SENSOR_FOCAL_PX, height / 2], [0, 0, 1]]
        )
        world_from_camera = np.eye(4)
        view = ReconstructedView(
            view_id=top.id,
            points=unproject_depth(depth, intrinsics, world_from_camera),
            depth=depth,
            confidence=(depth > 0).astype(np.float32),
            world_from_camera=world_from_camera,
            crop_box=(0, 0, width, height),
        )
        return Reconstruction(views=(view,), is_metric=True)
