"""Geometry helpers shared by the reconstruction models and the stages that read their output."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from weighealthy.domain import ReconstructedView, Reconstruction, View
from weighealthy.reconstruction.images import CropBox

# A normal sample's standard deviation is its median absolute deviation times this.
MAD_TO_SIGMA = 1.4826


def invert_pose(camera_from_world: np.ndarray) -> np.ndarray:
    """Invert a (3, 4) or (4, 4) rigid pose into a (4, 4) matrix."""
    rotation = camera_from_world[:3, :3]
    translation = camera_from_world[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def unproject_depth(
    depth: np.ndarray, intrinsics: np.ndarray, world_from_camera: np.ndarray
) -> np.ndarray:
    """Lift a depth map to world points of shape (H, W, 3)."""
    height, width = depth.shape
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    x = (columns - intrinsics[0, 2]) / intrinsics[0, 0] * depth
    y = (rows - intrinsics[1, 2]) / intrinsics[1, 1] * depth
    camera_points = np.stack([x, y, depth], axis=-1)
    return camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def camera_depth(points: np.ndarray, camera_from_world: np.ndarray) -> np.ndarray:
    """Return the camera-space depth of world points of shape (H, W, 3)."""
    rotation = camera_from_world[:3, :3]
    return points @ rotation[2] + camera_from_world[2, 3]


def view_focal_length(view: ReconstructedView) -> float:
    """Recover a View's focal length in depth-map pixels from its points and pose."""
    height, width = view.depth.shape
    columns = np.arange(width) - width / 2
    camera = (view.points - view.world_from_camera[:3, 3]) @ view.world_from_camera[:3, :3]
    off_axis = np.abs(columns) > width / 4
    ratios = columns[off_axis] * camera[:, off_axis, 2] / camera[:, off_axis, 0]
    return float(np.nanmedian(ratios))


def from_depth_maps(
    views: Sequence[View],
    crop_boxes: Sequence[CropBox],
    depth: np.ndarray,
    confidence: np.ndarray,
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray,
    is_metric: bool = False,
) -> Reconstruction:
    """Build a Reconstruction from per-View depth, confidence, poses and intrinsics."""
    reconstructed = []
    for index, (view, box) in enumerate(zip(views, crop_boxes, strict=True)):
        world_from_camera = invert_pose(camera_from_world[index])
        reconstructed.append(
            ReconstructedView(
                view_id=view.id,
                points=unproject_depth(depth[index], intrinsics[index], world_from_camera),
                depth=depth[index],
                confidence=confidence[index],
                world_from_camera=world_from_camera,
                crop_box=box,
            )
        )
    return Reconstruction(views=tuple(reconstructed), is_metric=is_metric)


def reliable_pixels(view: ReconstructedView, quantile: float) -> np.ndarray:
    """Mask the pixels at or above this quantile of the View's confidence.

    Zero confidence marks a pixel with no reading, as from a depth sensor, and never counts.
    """
    return (view.confidence >= np.quantile(view.confidence, quantile)) & (view.confidence > 0)


def resample_to_view(image: np.ndarray, view: ReconstructedView) -> np.ndarray:
    """Sample an array covering the original image onto the View's depth grid."""
    height, width = view.depth.shape
    x0, y0, x1, y1 = view.crop_box
    columns = (x0 + (np.arange(width) + 0.5) / width * (x1 - x0)).astype(int)
    rows = (y0 + (np.arange(height) + 0.5) / height * (y1 - y0)).astype(int)
    return image[np.ix_(rows, columns)]
