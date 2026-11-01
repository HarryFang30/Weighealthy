"""Scale from an MCard: measure its rectangle in 3D and compare with the true size."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from weighealthy.domain import Reconstruction, ViewMasks
from weighealthy.reconstruction.geometry import resample_to_view
from weighealthy.scale.base import ScaleError

CARD_LENGTH_M = 0.0856
CARD_WIDTH_M = 0.05398
ASPECT_TOLERANCE = 0.2
MIN_CARD_POINTS = 30
EXTENT_PERCENTILES = (0.5, 99.5)
EXTENT_SHARE = 0.99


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
            region = resample_to_view(card, view)
            if region.sum() < MIN_CARD_POINTS:
                continue
            length, width = rectangle_extent(view.points[region])
            if abs(length / width / true_aspect - 1) <= ASPECT_TOLERANCE:
                estimates.append(np.sqrt(self._length_m * self._width_m / (length * width)))
        if not estimates:
            raise ScaleError("No View shows a card with the expected shape.")
        return float(np.median(estimates))


def rectangle_extent(points: np.ndarray) -> tuple[float, float]:
    """Return the (long, short) side lengths of a roughly planar rectangle of 3D points."""
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    flat = centered @ axes[:2].T

    (_, _), (_, _), angle = cv2.minAreaRect(flat.astype(np.float32))
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
    aligned = flat @ rotation.T
    low, high = np.percentile(aligned, EXTENT_PERCENTILES, axis=0)
    extents = (high - low) / EXTENT_SHARE
    # Points sit at pixel centers, so the edges lie half a pixel further out on each side.
    pixel_pitch = np.sqrt(extents.prod() / len(points))
    sides = sorted(extents + pixel_pitch, reverse=True)
    return float(sides[0]), float(sides[1])
