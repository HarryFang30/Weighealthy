"""Text-prompted segmentation with SAM 3 through Hugging Face Transformers.

The image model uses the checkpoints in `facebook/sam3`. The checkpoints in `facebook/sam3.1` are
built for the official video predictor and do not load in this model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from weighealthy.domain import View, ViewMasks
from weighealthy.segmentation.base import ScoredMask, exclusive_food_masks, merge_instances

VESSEL_PROMPTS = ("plate", "bowl")
CARD_PROMPT = "card"


class Sam3Segmenter:
    def __init__(self, model: str, device: str, threshold: float = 0.5) -> None:
        self._model = Sam3Model.from_pretrained(model).to(device).eval()
        self._processor = Sam3Processor.from_pretrained(model)
        self._device = device
        self._threshold = threshold

    @torch.inference_mode()
    def segment(self, view: View, food_names: Sequence[str], find_card: bool = False) -> ViewMasks:
        image = Image.open(view.path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        vision_embeds = self._model.get_vision_features(pixel_values=inputs.pixel_values)
        original_sizes = inputs.get("original_sizes").tolist()

        def detect(prompt: str) -> ScoredMask | None:
            text_inputs = self._processor(text=prompt, return_tensors="pt").to(self._device)
            outputs = self._model(vision_embeds=vision_embeds, **text_inputs)
            result = self._processor.post_process_instance_segmentation(
                outputs,
                threshold=self._threshold,
                mask_threshold=0.5,
                target_sizes=original_sizes,
            )[0]
            return merge_instances(
                result["masks"].bool().cpu().numpy(), result["scores"].float().cpu().numpy()
            )

        foods = {name: found for name in food_names if (found := detect(name)) is not None}
        vessels = [found.mask for p in VESSEL_PROMPTS if (found := detect(p)) is not None]
        card = detect(CARD_PROMPT) if find_card else None
        return ViewMasks(
            foods=exclusive_food_masks(foods),
            vessel=np.logical_or.reduce(vessels) if vessels else None,
            card=card.mask if card else None,
        )
