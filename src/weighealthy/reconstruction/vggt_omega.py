"""VGGT-Omega reconstruction (https://github.com/facebookresearch/vggt-omega)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

from weighealthy.domain import Reconstruction, View
from weighealthy.reconstruction.geometry import from_depth_maps
from weighealthy.reconstruction.images import (
    crop_to_common_aspect,
    fixed_token_count,
    to_model_array,
)

TOKENS_PER_SIDE = 32
PATCH_SIZE = 16


class VggtOmegaReconstructor:
    def __init__(self, checkpoint: str, device: str) -> None:
        self._model = VGGTOmega()
        self._model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self._model.to(device).eval()
        self._device = device

    @torch.inference_mode()
    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        cropped = crop_to_common_aspect(views)
        array = to_model_array(cropped, fixed_token_count(TOKENS_PER_SIDE, PATCH_SIZE))
        images = torch.from_numpy(array).permute(0, 3, 1, 2).to(self._device)

        output = self._model(images)
        extrinsic, intrinsic = encoding_to_camera(output["pose_enc"], images.shape[-2:])

        return from_depth_maps(
            views,
            cropped.crop_boxes,
            depth=np.squeeze(output["depth"][0].float().cpu().numpy(), axis=-1),
            confidence=output["depth_conf"][0].float().cpu().numpy(),
            camera_from_world=extrinsic[0].float().cpu().numpy(),
            intrinsics=intrinsic[0].float().cpu().numpy(),
        )
