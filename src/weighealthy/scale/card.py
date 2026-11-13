"""Scale from an MCard: find its corners, place them on its plane, and compare its sides.

Lines fitted to the four sides of the card's mask meet where a square-cornered card would have its
corners, at sub-pixel positions in the full-resolution image. The camera rays through those corners
meet the plane fitted to the card's points, which is steadier than any single pixel's depth. The
long and short sides in Reconstruction units then give the scale; the median over Views is returned.
"""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from weighealthy.domain import ReconstructedView, Reconstruction, ViewMasks
from weighealthy.reconstruction.geometry import MAD_TO_SIGMA, resample_to_view
from weighealthy.scale.base import ScaleError

CARD_LENGTH_M = 0.0856
CARD_WIDTH_M = 0.05398
ASPECT_TOLERANCE = 0.15
MIN_CARD_PIXELS = 30
# Each side's line is fitted on its middle, away from the card's rounded corners. The first pass
# searches a wide band around the chord between two rough corners, which sit on the rounding.
CORNER_MARGIN = 0.2
SIDE_SEARCH_SHARE = 0.05
SIDE_SEARCH_MIN_PX = 6.0
SIDE_TOLERANCE_PX = 1.5
APPROXIMATION_SHARES = (0.02, 0.03, 0.05, 0.08, 0.12)
PLANE_TRIM_ROUNDS = 2
PLANE_TRIM_DEVIATIONS = 3.0


class CardAnchor:
    def __init__(self, length_m: float = CARD_LENGTH_M, width_m: float = CARD_WIDTH_M) -> None:
        self._length_m = length_m
        self._width_m = width_m

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        estimates = []
        true_aspect = self._length_m / self._width_m
        for view in reconstruction.views:
            card = masks[view.view_id].card
            if card is None:
                continue
            sides = card_sides(card, view)
            if sides is None:
                continue
            length, width = sides
            if abs(length / width / true_aspect - 1) <= ASPECT_TOLERANCE:
                estimates.append(np.sqrt(self._length_m * self._width_m / (length * width)))
        if not estimates:
            raise ScaleError("No View shows a card with the expected shape.")
        return float(np.median(estimates))


def card_sides(card: np.ndarray, view: ReconstructedView) -> tuple[float, float] | None:
    """Return the card's (long, short) sides in Reconstruction units, or None if not measurable."""
    region = resample_to_view(card, view) & (view.confidence > 0)
    corners = card_corners(card)
    if corners is None or region.sum() < MIN_CARD_PIXELS:
        return None
    x0, y0, x1, y1 = view.crop_box
    if not ((corners >= (x0, y0)) & (corners <= (x1, y1))).all():
        return None
    normal, offset = _fit_plane(view.points[region])
    center = view.world_from_camera[:3, 3]
    placed = []
    for corner in corners:
        direction = _ray(view, corner)
        facing = normal @ direction
        if abs(facing) < 1e-9:
            return None
        placed.append(center + (offset - normal @ center) / facing * direction)
    placed = np.array(placed)
    lengths = np.linalg.norm(placed - np.roll(placed, -1, axis=0), axis=1)
    first, second = (lengths[0] + lengths[2]) / 2, (lengths[1] + lengths[3]) / 2
    return float(max(first, second)), float(min(first, second))


def card_corners(card: np.ndarray) -> np.ndarray | None:
    """Return the four corners of a card mask in order around it, or None if it is no quadrilateral.

    Coordinates are continuous image coordinates, in which pixel (x, y) covers [x, x + 1] by
    [y, y + 1]. A card touching the image's border may be cut off, so it gives None.
    """
    if card[0].any() or card[-1].any() or card[:, 0].any() or card[:, -1].any():
        return None
    contours, _ = cv2.findContours(card.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(outline)
    perimeter = cv2.arcLength(hull, True)
    quad = next(
        (
            found[:, 0, :].astype(float)
            for share in APPROXIMATION_SHARES
            if len(found := cv2.approxPolyDP(hull, share * perimeter, True)) == 4
        ),
        None,
    )
    if quad is None:
        return None

    boundary = outline[:, 0, :].astype(float)
    centroid = quad.mean(axis=0)
    lines = []
    for k in range(4):
        start, end = quad[k], quad[(k + 1) % 4]
        length = np.linalg.norm(end - start)
        unit = (end - start) / length
        relative = boundary - start
        along = relative @ unit / length
        across = np.abs(relative @ np.array([-unit[1], unit[0]]))
        middle_part = (along > CORNER_MARGIN) & (along < 1 - CORNER_MARGIN)
        side = boundary[
            middle_part & (across < max(SIDE_SEARCH_MIN_PX, SIDE_SEARCH_SHARE * length))
        ]
        if len(side) < 2:
            return None
        middle, direction = _line(side)
        normal = np.array([-direction[1], direction[0]])
        side = side[np.abs((side - middle) @ normal) < SIDE_TOLERANCE_PX]
        if len(side) < 2:
            return None
        middle, direction = _line(side)
        outward = np.array([-direction[1], direction[0]])
        if (middle - centroid) @ outward < 0:
            outward = -outward
        # Boundary pixels' centers sit half a pixel inside the card's edge.
        lines.append((middle + 0.5 + 0.5 * outward, direction))
    return np.array([_intersection(lines[k - 1], lines[k]) for k in range(4)])


def _line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (a point on it, unit direction) of the least-squares line through 2D points."""
    middle = points.mean(axis=0)
    return middle, np.linalg.svd(points - middle)[2][0]


def _intersection(first, second) -> np.ndarray:
    (point_a, direction_a), (point_b, direction_b) = first, second
    steps = np.linalg.solve(np.column_stack([direction_a, -direction_b]), point_b - point_a)
    return point_a + steps[0] * direction_a


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (unit normal, offset) of the plane normal @ x = offset, trimming outliers."""
    keep = np.ones(len(points), dtype=bool)
    for _ in range(PLANE_TRIM_ROUNDS + 1):
        middle = points[keep].mean(axis=0)
        normal = np.linalg.svd(points[keep] - middle, full_matrices=False)[2][2]
        residuals = np.abs((points - middle) @ normal)
        spread = np.median(residuals[keep]) * MAD_TO_SIGMA
        keep = residuals <= PLANE_TRIM_DEVIATIONS * max(spread, 1e-12)
    return normal, float(normal @ middle)


def _ray(view: ReconstructedView, corner: np.ndarray) -> np.ndarray:
    """Unit direction from the View's camera through a point given in original image coordinates."""
    height, width = view.depth.shape
    x0, y0, x1, y1 = view.crop_box
    column = (corner[0] - x0) / (x1 - x0) * width - 0.5
    row = (corner[1] - y0) / (y1 - y0) * height - 0.5
    left = int(np.clip(np.floor(column), 0, width - 2))
    top = int(np.clip(np.floor(row), 0, height - 2))
    fx, fy = column - left, row - top
    rays = view.points[top : top + 2, left : left + 2] - view.world_from_camera[:3, 3]
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    weights = np.array([[(1 - fy) * (1 - fx), (1 - fy) * fx], [fy * (1 - fx), fy * fx]])
    direction = (rays * weights[..., None]).sum(axis=(0, 1))
    return direction / np.linalg.norm(direction)
