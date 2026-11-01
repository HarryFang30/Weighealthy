"""Depth Anything 3 reconstruction (https://github.com/ByteDance-Seed/Depth-Anything-3)."""

from __future__ import annotations

from collections.abc import Sequence

from depth_anything_3.api import DepthAnything3

from weighealthy.domain import Reconstruction, View
from weighealthy.reconstruction.geometry import from_depth_maps
from weighealthy.reconstruction.images import crop_to_common_aspect


class DepthAnything3Reconstructor:
    def __init__(self, model: str, device: str) -> None:
        self._model = DepthAnything3.from_pretrained(model).to(device)
        self._is_metric = "NESTED" in model.upper() or "METRIC" in model.upper()

    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        cropped = crop_to_common_aspect(views)
        prediction = self._model.inference(cropped.images)
        return from_depth_maps(
            views,
            cropped.crop_boxes,
            depth=prediction.depth,
            confidence=prediction.conf,
            camera_from_world=prediction.extrinsics,
            intrinsics=prediction.intrinsics,
            is_metric=self._is_metric,
        )
