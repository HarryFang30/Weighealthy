"""Draw Food Masks over a View beside a table of Estimates, like the proposal's teaser figure."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from weighealthy.domain import DishEstimate

PALETTE = [
    (255, 152, 48),
    (164, 217, 95),
    (67, 170, 80),
    (255, 92, 92),
    (155, 89, 182),
    (26, 188, 170),
    (140, 120, 255),
    (130, 200, 255),
    (240, 200, 70),
    (230, 120, 170),
]
PANEL_WIDTH = 460
FILL_OPACITY = 0.38
OUTLINE_PIXELS = 3
PANEL_COLOR = (16, 24, 32)
TEXT_COLOR = (240, 244, 248)
MUTED_COLOR = (150, 170, 185)


def render_breakdown(
    image_path: Path, food_masks: Mapping[str, np.ndarray], estimate: DishEstimate
) -> Image.Image:
    """Return the View with numbered Food Masks and a panel of grams and calories per food."""
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    names = [food.label.name for food in estimate.foods]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}

    for name in names:
        mask = food_masks.get(name)
        if mask is None or not mask.any():
            continue
        color = np.array(colors[name], dtype=np.float32)
        image[mask] = (1 - FILL_OPACITY) * image[mask] + FILL_OPACITY * color
        outline = mask & ~ndimage.binary_erosion(mask, iterations=OUTLINE_PIXELS)
        image[outline] = color

    photo = Image.fromarray(image.astype(np.uint8))
    canvas = Image.new("RGB", (photo.width + PANEL_WIDTH, photo.height), PANEL_COLOR)
    canvas.paste(photo, (0, 0))
    draw = ImageDraw.Draw(canvas)
    _draw_markers(draw, food_masks, names, colors, photo.height)
    _draw_panel(draw, photo.width, photo.height, estimate, colors)
    return canvas


def _draw_markers(draw, food_masks, names, colors, image_height: int) -> None:
    radius = max(12, image_height // 40)
    font = ImageFont.load_default(size=radius)
    for number, name in enumerate(names, start=1):
        mask = food_masks.get(name)
        if mask is None or not mask.any():
            continue
        labeled, regions = ndimage.label(mask)
        sizes = ndimage.sum_labels(mask, labeled, index=range(1, regions + 1))
        row, column = ndimage.center_of_mass(mask, labeled, int(np.argmax(sizes)) + 1)
        box = (column - radius, row - radius, column + radius, row + radius)
        draw.ellipse(box, fill=colors[name], outline="white", width=2)
        draw.text((column, row), str(number), fill="white", font=font, anchor="mm")


def _draw_panel(draw, left: int, height: int, estimate: DishEstimate, colors) -> None:
    title = ImageFont.load_default(size=32)
    body = ImageFont.load_default(size=20)
    total = ImageFont.load_default(size=30)
    margin = left + 28
    right = left + PANEL_WIDTH - 28

    draw.text((margin, 28), "Food Breakdown", fill=TEXT_COLOR, font=title)
    y = 90
    row_height = min(48, (height - 240) // max(1, len(estimate.foods)))
    for food in estimate.foods:
        name = food.label.name
        draw.ellipse((margin, y + 4, margin + 18, y + 22), fill=colors[name])
        draw.text((margin + 30, y), name[:20], fill=TEXT_COLOR, font=body)
        draw.text((right - 110, y), f"{food.mass_g:.0f} g", fill=TEXT_COLOR, font=body, anchor="ra")
        draw.text(
            (right, y), f"{food.energy_kcal:.0f} kcal", fill=TEXT_COLOR, font=body, anchor="ra"
        )
        y += row_height

    draw.line((margin, height - 120, right, height - 120), fill=MUTED_COLOR)
    draw.text((margin, height - 104), "Estimated total", fill=MUTED_COLOR, font=body)
    summary = f"{estimate.mass_g:.0f} g  ·  {estimate.energy_kcal:.0f} kcal"
    draw.text((margin, height - 72), summary, fill=TEXT_COLOR, font=total)
