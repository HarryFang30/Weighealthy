"""Correct a Reconstruction with a View's known focal length.

A model that reads a View's focal length too long keeps the depth along each ray but draws the
rays too close together, so the scene comes out too narrow for its depth. An MCard then fixes the
width, and food comes out too tall by the same ratio. Stretching the Reconstruction across that
View's line of sight until its rays match the known focal length removes the ratio. The other
Views move with it and keep their rotations, which is approximate for Views that look across the
stretch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from weighealthy.domain import Reconstruction, View, ViewKind
from weighealthy.reconstruction.base import Reconstructor
from weighealthy.reconstruction.geometry import view_focal_length


class KnownFocalLength:
    """Wraps a Reconstructor so that its Reconstructions follow a View's known focal length."""

    def __init__(self, reconstructor: Reconstructor) -> None:
        self._reconstructor = reconstructor

    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        return correct_focal_length(self._reconstructor.reconstruct(views), views)


def correct_focal_length(reconstruction: Reconstruction, views: Sequence[View]) -> Reconstruction:
    """Return the Reconstruction stretched to the reference View's known focal length.

    The reference is the Top-down View when its focal length is known, since food height is
    measured close to its line of sight, and otherwise the first View with one. Without any, the
    Reconstruction is returned unchanged.
    """
    known = [view for view in views if view.focal_length_px is not None]
    if not known:
        return reconstruction
    reference = next((view for view in known if view.kind is ViewKind.TOP_DOWN), known[0])
    view = reconstruction.view(reference.id)
    x0, _, x1, _ = view.crop_box
    estimated = view_focal_length(view) * (x1 - x0) / view.depth.shape[1]
    ratio = estimated / reference.focal_length_px

    rotation, center = view.world_from_camera[:3, :3], view.world_from_camera[:3, 3]
    # Symmetric, so it multiplies row vectors as it is.
    stretch = rotation @ np.diag([ratio, ratio, 1.0]) @ rotation.T

    def stretched(points: np.ndarray) -> np.ndarray:
        return (points - center) @ stretch + center

    corrected = []
    for each in reconstruction.views:
        pose = each.world_from_camera.copy()
        pose[:3, 3] = stretched(pose[:3, 3])
        corrected.append(replace(each, points=stretched(each.points), world_from_camera=pose))
    return replace(reconstruction, views=tuple(corrected))
