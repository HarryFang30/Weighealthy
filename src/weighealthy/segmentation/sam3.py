"""Text-prompted segmentation with SAM 3 through Hugging Face Transformers.

The image model uses the checkpoint in `facebook/sam3`. The one in `facebook/sam3.1` is built for
the official video predictor and has no Transformers integration; see docs/adr/0004.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from weighealthy.domain import View, ViewMasks
from weighealthy.segmentation.base import (
    fit_prompt,
    food_masks_in_region,
    merge_instances,
    split_by_evidence,
    strongest_instance,
)

FOOD_PROMPT = "food"
VESSEL_PROMPTS = ("plate", "bowl")
CARD_PROMPT = "credit card"
# A capture holds one MCard, so its best detection is kept even when weak: true-size cards pasted
# onto Nutrition5k's table scored 0.16 to 0.63. The card anchor rejects a detection of the wrong
# shape.
CARD_MIN_SCORE = 0.1
WEAK_NAME_SCORE = 0.25
# How the food region is divided among the names: "text" keeps each name's detections above
# WEAK_NAME_SCORE and gives the rest to the nearest one; "softnorm" gives each pixel to the name
# with the most evidence there, scaled to that name's peak. See docs/adr/0014.
SplitRule = Literal["text", "softnorm"]


class Sam3Segmenter:
    def __init__(
        self, model: str, device: str, threshold: float = 0.5, split: SplitRule = "text"
    ) -> None:
        self._model = Sam3Model.from_pretrained(model).to(device).eval()
        self._processor = Sam3Processor.from_pretrained(model)
        self._device = device
        self._threshold = threshold
        self._split = split

    @torch.inference_mode()
    def segment(self, view: View, food_names: Sequence[str], find_card: bool = False) -> ViewMasks:
        image = Image.open(view.path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        vision_embeds = self._model.get_vision_features(pixel_values=inputs.pixel_values)
        original_sizes = inputs.get("original_sizes").tolist()

        def run(prompt: str):
            text = fit_prompt(self._processor.tokenizer, prompt)
            text_inputs = self._processor(text=text, return_tensors="pt").to(self._device)
            return self._model(vision_embeds=vision_embeds, **text_inputs)

        def detect(prompt: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
            result = self._processor.post_process_instance_segmentation(
                run(prompt),
                threshold=threshold,
                mask_threshold=0.5,
                target_sizes=original_sizes,
            )[0]
            return result["masks"].bool().cpu().numpy(), result["scores"].float().cpu().numpy()

        def evidence(prompt: str) -> torch.Tensor:
            """The prompt's strongest instance score times mask probability, at every pixel."""
            outputs = run(prompt)
            scores = outputs.pred_logits.sigmoid()[0]
            if outputs.presence_logits is not None:
                scores = scores * outputs.presence_logits.sigmoid()[0]
            return (scores[:, None, None] * outputs.pred_masks.sigmoid()[0]).amax(dim=0)

        def merged(prompt: str):
            return merge_instances(*detect(prompt, self._threshold))

        food_region = merged(FOOD_PROMPT)
        if self._split == "softnorm" and food_region is not None and food_names:
            maps = torch.stack([evidence(name) for name in food_names])[None].float()
            maps = torch.nn.functional.interpolate(maps, size=original_sizes[0], mode="bilinear")
            foods = split_by_evidence(food_region.mask, maps[0].cpu().numpy(), food_names)
        else:
            foods = food_masks_in_region(
                {name: detect(name, WEAK_NAME_SCORE) for name in food_names},
                food_region.mask if food_region else None,
                self._threshold,
            )
        vessels = [found.mask for p in VESSEL_PROMPTS if (found := merged(p)) is not None]
        card = strongest_instance(*detect(CARD_PROMPT, CARD_MIN_SCORE)) if find_card else None
        return ViewMasks(
            foods=foods,
            vessel=np.logical_or.reduce(vessels) if vessels else None,
            card=card,
        )
