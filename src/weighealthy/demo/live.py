"""A Dish photographed live, one photo at a time, each segmented as it arrives.

Segmentation takes most of a Dish's time on the GPU, about a second per photo. On stage the photos
come a few seconds apart, so segmenting each one while the next is taken leaves only
reconstruction and measurement after the last photo. It also shows at once whether a photo has the
food and a card that can be measured, while it can still be taken again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from weighealthy.domain import ViewMasks
from weighealthy.scale.card import card_corners
from weighealthy.viz.overlay import draw_food_masks, name_colors

# A photo is named by its place: "top" for the photo from above, or a side photo's number.
SLOT_PATTERN = r"top|[1-9]|1[0-6]"
CHECKS_DIR = "checks"
CHECK_SIDE_PX = 640
TOP_CHECK_SIDE_PX = 1280
CHECK_QUALITY = 85
CHECK_OUTLINE_PIXELS = 2
CARD_INK = (255, 255, 255)
UNMEASURABLE_CARD_INK = (255, 214, 10)


@dataclass
class LiveCapture:
    """A capture folder that fills one photo at a time, and each photo's Food Masks so far."""

    folder: Path
    food_names: tuple[str, ...]
    masks: dict[str, ViewMasks] = field(default_factory=dict)


@dataclass(frozen=True)
class ViewCheck:
    """What one photo shows: whether its card can be measured, and how much of it each food is."""

    view_id: str
    card: bool
    food_shares: dict[str, float]
    seconds: float


def side_number(slot: str) -> int | None:
    """Return a slot's side photo number, or None for the photo from above."""
    if not re.fullmatch(SLOT_PATTERN, slot):
        raise ValueError(f"No photo slot {slot!r}: use 'top' or a side photo's number, 1 to 16.")
    return None if slot == "top" else int(slot)


def check_view(
    view_id: str, masks: ViewMasks, food_names: tuple[str, ...], seconds: float
) -> ViewCheck:
    """Say whether a photo's card has four measurable corners, and each food's share of it."""
    card = masks.card is not None and card_corners(masks.card) is not None
    shares = {}
    for name in food_names:
        mask = masks.foods.get(name)
        shares[name] = float(mask.mean()) if mask is not None else 0.0
    return ViewCheck(view_id=view_id, card=card, food_shares=shares, seconds=seconds)


def check_path(folder: Path, view_id: str) -> Path:
    return folder / CHECKS_DIR / f"{view_id}.jpg"


def render_check(
    photo: Path,
    masks: ViewMasks,
    food_names: tuple[str, ...],
    output: Path,
    side_px: int = CHECK_SIDE_PX,
) -> None:
    """Draw a copy of the photo, no longer than side_px, with each food tinted in its marker's
    color and the card outlined: in white when its corners can be measured, in yellow if not.
    """
    with Image.open(photo) as opened:
        image = opened.convert("RGB")
    full_size = image.size
    image.thumbnail((side_px, side_px), Image.LANCZOS)
    small = {
        name: _shrink(mask, image.size) for name, mask in masks.foods.items() if mask is not None
    }
    drawn = draw_food_masks(
        np.asarray(image, dtype=np.float32),
        small,
        name_colors(food_names),
        outline_pixels=CHECK_OUTLINE_PIXELS,
    )
    picture = Image.fromarray(drawn.astype(np.uint8))
    if masks.card is not None and masks.card.any():
        _draw_card(ImageDraw.Draw(picture), masks.card, full_size, picture.size)
    output.parent.mkdir(parents=True, exist_ok=True)
    picture.save(output, "JPEG", quality=CHECK_QUALITY)


def _shrink(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)
    return np.asarray(resized) > 127


def _draw_card(
    draw: ImageDraw.ImageDraw,
    card: np.ndarray,
    full_size: tuple[int, int],
    size: tuple[int, int],
) -> None:
    scale = np.array(size, dtype=float) / np.array(full_size, dtype=float)
    corners = card_corners(card)
    if corners is not None:
        points = [tuple(corner * scale) for corner in corners]
        draw.polygon(points, outline=CARD_INK, width=3)
        for x, y in points:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=CARD_INK)
        return
    rows, columns = np.nonzero(card)
    box = (
        columns.min() * scale[0],
        rows.min() * scale[1],
        (columns.max() + 1) * scale[0],
        (rows.max() + 1) * scale[1],
    )
    draw.rectangle(box, outline=UNMEASURABLE_CARD_INK, width=3)
