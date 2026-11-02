"""VGGT reconstruction (https://github.com/facebookresearch/vggt)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from weighealthy.domain import ReconstructedView, Reconstruction, View
from weighealthy.reconstruction.geometry import camera_depth, from_depth_maps, invert_pose
from weighealthy.reconstruction.images import crop_to_common_aspect, fixed_width, to_model_array

INPUT_WIDTH = 518
PATCH_SIZE = 14


class VggtReconstructor:
    def __init__(self, model: str, device: str, head: Literal["depth", "point"] = "depth") -> None:
        self._model = VGGT.from_pretrained(model).to(device).eval()
        self._device = device
        self._head = head

    @torch.inference_mode()
    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        cropped = crop_to_common_aspect(views)
        array = to_model_array(cropped, fixed_width(INPUT_WIDTH, PATCH_SIZE))
        images = torch.from_numpy(array).permute(0, 3, 1, 2).to(self._device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self._model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(output["pose_enc"], images.shape[-2:])
        camera_from_world = extrinsic[0].float().cpu().numpy()

        if self._head == "point":
            points = output["world_points"][0].float().cpu().numpy()
            confidence = output["world_points_conf"][0].float().cpu().numpy()
            return Reconstruction(
                views=tuple(
                    ReconstructedView(
                        view_id=view.id,
                        points=points[i],
                        depth=camera_depth(points[i], camera_from_world[i]),
                        confidence=confidence[i],
                        world_from_camera=invert_pose(camera_from_world[i]),
                        crop_box=cropped.crop_boxes[i],
                    )
                    for i, view in enumerate(views)
                )
            )

        return from_depth_maps(
            views,
            cropped.crop_boxes,
            depth=np.squeeze(output["depth"][0].float().cpu().numpy(), axis=-1),
            confidence=output["depth_conf"][0].float().cpu().numpy(),
            camera_from_world=camera_from_world,
            intrinsics=intrinsic[0].float().cpu().numpy(),
        )
