"""Draw Food Masks over a View beside a table of Estimates, like the proposal's teaser figure."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from weighealthy.domain import DishEstimate

Color = tuple[int, int, int]

PALETTE: list[Color] = [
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
# The photo's height over a marker's radius. Without the panel the markers are larger, since they
# alone tie each food to a list beside the photo, which is then shown small.
HEIGHT_OVER_RADIUS = 40
HEIGHT_OVER_LONE_RADIUS = 24
MIN_RADIUS_PX = 12
PANEL_COLOR = (16, 24, 32)
DARK_INK = (29, 29, 31)
LIGHT_INK = (255, 255, 255)
TEXT_COLOR = (240, 244, 248)
MUTED_COLOR = (150, 170, 185)


def food_colors(estimate: DishEstimate) -> dict[str, Color]:
    """Return the color each food is drawn in, in the order of the Estimate's foods."""
    return name_colors(food.label.name for food in estimate.foods)


def name_colors(names: Iterable[str]) -> dict[str, Color]:
    """Return the color each named food is drawn in, by its place among the names.

    An Estimate lists its foods in the order they were named, so a View drawn before the Estimate
    exists gives each food the color its marker will have.
    """
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


def draw_food_masks(
    image: np.ndarray,
    food_masks: Mapping[str, np.ndarray],
    colors: Mapping[str, Color],
    outline_pixels: int = OUTLINE_PIXELS,
) -> np.ndarray:
    """Tint and outline each food's mask in its color, on a float RGB image, and return it."""
    for name, color in colors.items():
        mask = food_masks.get(name)
        if mask is None or not mask.any():
            continue
        fill = np.array(color, dtype=np.float32)
        image[mask] = (1 - FILL_OPACITY) * image[mask] + FILL_OPACITY * fill
        outline = mask & ~ndimage.binary_erosion(mask, iterations=outline_pixels)
        image[outline] = fill
    return image


def marker_centers(food_masks: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Return where each food's marker goes, (x, y) in pixels: the center of its largest region.

    A food without a mask, or with an empty one, gets no marker.
    """
    centers = {}
    for name, mask in food_masks.items():
        if mask is None or not mask.any():
            continue
        labeled, regions = ndimage.label(mask)
        sizes = ndimage.sum_labels(mask, labeled, index=range(1, regions + 1))
        row, column = ndimage.center_of_mass(mask, labeled, int(np.argmax(sizes)) + 1)
        centers[name] = (float(column), float(row))
    return centers


def marker_ink(color: Color) -> Color:
    """Return the ink, dark or light, that reads better on a marker of this color."""
    red, green, blue = (
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in (channel / 255 for channel in color)
    )
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    # The luminance at which both inks contrast equally, by the WCAG contrast ratio.
    return DARK_INK if luminance > 0.2 else LIGHT_INK


def render_breakdown(
    image_path: Path,
    food_masks: Mapping[str, np.ndarray],
    estimate: DishEstimate,
    panel: bool = True,
) -> Image.Image:
    """Return the View with numbered Food Masks and a panel of grams and calories per food.

    Without the panel it is the View alone, for a page that lists the foods itself: a food's
    number is its place in the Estimate and its color the one food_colors gives.
    """
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    colors = food_colors(estimate)
    names = list(colors)
    image = draw_food_masks(image, food_masks, colors)

    photo = Image.fromarray(image.astype(np.uint8))
    if not panel:
        radius = photo.height // HEIGHT_OVER_LONE_RADIUS
        _draw_markers(ImageDraw.Draw(photo), food_masks, names, colors, radius)
        return photo
    canvas = Image.new("RGB", (photo.width + PANEL_WIDTH, photo.height), PANEL_COLOR)
    canvas.paste(photo, (0, 0))
    draw = ImageDraw.Draw(canvas)
    _draw_markers(draw, food_masks, names, colors, photo.height // HEIGHT_OVER_RADIUS)
    _draw_panel(draw, photo.width, photo.height, estimate, colors)
    return canvas


def _draw_markers(
    draw: ImageDraw.ImageDraw,
    food_masks: Mapping[str, np.ndarray],
    names: Sequence[str],
    colors: Mapping[str, Color],
    radius: int,
) -> None:
    """Number each food at the center of its largest region."""
    radius = max(MIN_RADIUS_PX, radius)
    font = ImageFont.load_default(size=radius)
    centers = marker_centers(food_masks)
    for number, name in enumerate(names, start=1):
        if name not in centers:
            continue
        column, row = centers[name]
        box = (column - radius, row - radius, column + radius, row + radius)
        draw.ellipse(box, fill=colors[name], outline="white", width=max(2, radius // 10))
        draw.text((column, row), str(number), fill=marker_ink(colors[name]), font=font, anchor="mm")


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    left: int,
    height: int,
    estimate: DishEstimate,
    colors: Mapping[str, Color],
) -> None:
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
