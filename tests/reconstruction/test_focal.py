from dataclasses import replace

import numpy as np
import pytest

from fakes import FakeReconstructor
from weighealthy.domain import Reconstruction, View, ViewKind
from weighealthy.reconstruction.focal import KnownFocalLength, correct_focal_length
from weighealthy.reconstruction.geometry import from_depth_maps

FOCAL = 300.0
RATIO = 1.15
# The depth grid is half the image's size, so the image's focal length is twice the grid's.
TOP = View("top", "top.jpg", ViewKind.TOP_DOWN, focal_length_px=2 * FOCAL)


def _top_down(focal: float) -> Reconstruction:
    """A sloping surface with a box on it, seen by a turned and shifted camera."""
    columns = np.arange(80)[None, :].repeat(60, axis=0)
    depth = 0.4 + 0.001 * columns
    depth[20:40, 30:50] -= 0.03
    turn = 0.5
    camera_from_world = np.eye(4)[:3]
    camera_from_world[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    camera_from_world[:, 3] = [0.05, -0.02, 0.1]
    return from_depth_maps(
        [TOP],
        crop_boxes=[(0, 0, 160, 120)],
        depth=depth[None],
        confidence=np.ones((1, 60, 80)),
        camera_from_world=camera_from_world[None],
        intrinsics=np.array([[focal, 0, 40.0], [0, focal, 30.0], [0, 0, 1]])[None],
    )


def test_known_focal_length_spreads_the_rays_of_a_view_read_too_narrow():
    reconstructor = KnownFocalLength(FakeReconstructor(_top_down(RATIO * FOCAL)))
    corrected = reconstructor.reconstruct([TOP])
    assert np.allclose(corrected.view("top").points, _top_down(FOCAL).view("top").points)


def test_other_views_move_with_the_top_down_view():
    top = _top_down(RATIO * FOCAL).view("top")
    side_pose = top.world_from_camera.copy()
    side_pose[:3, 3] += [0.3, 0.0, 0.2]
    side = replace(top, view_id="side", world_from_camera=side_pose)
    # A Side View's own focal length is ignored while the Top-down View states one.
    views = [View("side", "side.jpg", ViewKind.SIDE, focal_length_px=1.0), TOP]

    corrected = correct_focal_length(Reconstruction((top, side)), views)

    assert np.allclose(corrected.view("side").points, _top_down(FOCAL).view("top").points)
    rotation, center = top.world_from_camera[:3, :3], top.world_from_camera[:3, 3]
    before = (side_pose[:3, 3] - center) @ rotation
    after = (corrected.view("side").world_from_camera[:3, 3] - center) @ rotation
    assert after == pytest.approx(before * [RATIO, RATIO, 1.0])


def test_without_a_known_focal_length_the_reconstruction_is_unchanged():
    reconstruction = _top_down(RATIO * FOCAL)
    unknown = [View("top", "top.jpg", ViewKind.TOP_DOWN)]
    assert correct_focal_length(reconstruction, unknown) is reconstruction
