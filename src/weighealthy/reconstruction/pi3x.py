"""Pi3X reconstruction (https://github.com/yyfz/Pi3)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from pi3.models.pi3x import Pi3X

from weighealthy.domain import ReconstructedView, Reconstruction, View
from weighealthy.reconstruction.images import crop_to_common_aspect, pixel_budget, to_model_array

PIXEL_LIMIT = 255_000
PATCH_SIZE = 14


class Pi3xReconstructor:
    def __init__(self, model: str, device: str) -> None:
        self._model = Pi3X.from_pretrained(model).eval()
        self._model.disable_multimodal()
        self._model.to(device)
        self._device = device

    @torch.inference_mode()
    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        cropped = crop_to_common_aspect(views)
        array = to_model_array(cropped, pixel_budget(PIXEL_LIMIT, PATCH_SIZE))
        images = torch.from_numpy(array).permute(0, 3, 1, 2).to(self._device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self._model(images[None])

        points = output["points"][0].float().cpu().numpy()
        depth = output["local_points"][0][..., 2].float().cpu().numpy()
        confidence = torch.sigmoid(output["conf"][0][..., 0]).float().cpu().numpy()
        poses = output["camera_poses"][0].float().cpu().numpy()

        return Reconstruction(
            views=tuple(
                ReconstructedView(
                    view_id=view.id,
                    points=points[i],
                    depth=depth[i],
                    confidence=confidence[i],
                    world_from_camera=poses[i],
                    crop_box=cropped.crop_boxes[i],
                )
                for i, view in enumerate(views)
            ),
            # Its approximate metric scale read Dishes about nine times too large at plate distance.
            is_metric=False,
        )
