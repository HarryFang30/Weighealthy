"""Prepare a View Set for a reconstruction model.

Models need one image size per batch, and padding causes artifacts, so Views of different aspect
ratios are center-cropped to the narrowest one. Each View records its crop box, which maps depth
pixels back to the original image.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from weighealthy.domain import View

CropBox = tuple[int, int, int, int]
SizeRule = Callable[[float], tuple[int, int]]


@dataclass(frozen=True)
class CroppedViews:
    images: list[Image.Image]
    crop_boxes: list[CropBox]


def crop_to_common_aspect(views: Sequence[View]) -> CroppedViews:
    """Center-crop every View to the narrowest width-to-height ratio in the set."""
    originals = [Image.open(view.path).convert("RGB") for view in views]
    aspect = min(image.width / image.height for image in originals)
    boxes = [_center_box(image.width, image.height, aspect) for image in originals]
    return CroppedViews([img.crop(box) for img, box in zip(originals, boxes, strict=True)], boxes)


def to_model_array(cropped: CroppedViews, size_rule: SizeRule) -> np.ndarray:
    """Resize cropped Views to the model's input size: (N, H, W, 3) floats in [0, 1]."""
    first = cropped.images[0]
    width, height = size_rule(first.width / first.height)
    resized = [image.resize((width, height), Image.BICUBIC) for image in cropped.images]
    return np.stack([np.asarray(image, dtype=np.float32) / 255.0 for image in resized])


def fixed_width(width: int, patch: int) -> SizeRule:
    """Keep the width and round the height to a multiple of the patch size."""

    def rule(aspect: float) -> tuple[int, int]:
        return width, max(1, round(width / aspect / patch)) * patch

    return rule


def fixed_token_count(tokens_per_side: int, patch: int) -> SizeRule:
    """Keep about tokens_per_side**2 patches whatever the aspect ratio."""

    def rule(aspect: float) -> tuple[int, int]:
        columns = max(1, round(tokens_per_side * np.sqrt(aspect)))
        rows = max(1, round(tokens_per_side**2 / (tokens_per_side * np.sqrt(aspect))))
        return columns * patch, rows * patch

    return rule


def pixel_budget(pixels: int, patch: int) -> SizeRule:
    """Use as many pixels as the budget allows, on a patch-size grid."""

    def rule(aspect: float) -> tuple[int, int]:
        height = np.sqrt(pixels / aspect)
        columns, rows = round(height * aspect / patch), round(height / patch)
        while (columns * patch) * (rows * patch) > pixels:
            if columns / rows > aspect:
                columns -= 1
            else:
                rows -= 1
        return columns * patch, rows * patch

    return rule


def _center_box(width: int, height: int, aspect: float) -> CropBox:
    new_width = min(width, round(height * aspect))
    left = (width - new_width) // 2
    return left, 0, left + new_width, height
