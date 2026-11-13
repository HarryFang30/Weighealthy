import numpy as np

from weighealthy.domain import ReconstructedView, View, ViewKind
from weighealthy.reconstruction.geometry import (
    camera_depth,
    from_depth_maps,
    invert_pose,
    reliable_pixels,
    resample_to_view,
    unproject_depth,
)

INTRINSICS = np.array([[100.0, 0, 2.0], [0, 100.0, 1.0], [0, 0, 1]])


def _rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_invert_pose_round_trips():
    camera_from_world = np.eye(4)
    camera_from_world[:3, :3] = _rotation_z(0.4)
    camera_from_world[:3, 3] = [1, 2, 3]
    assert np.allclose(invert_pose(camera_from_world) @ camera_from_world, np.eye(4))


def test_unproject_places_the_principal_point_on_the_optical_axis():
    depth = np.full((3, 5), 2.0)
    points = unproject_depth(depth, INTRINSICS, np.eye(4))
    assert np.allclose(points[1, 2], [0, 0, 2])
    assert np.allclose(points[1, 3], [0.02, 0, 2])


def test_camera_depth_inverts_unprojection():
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = _rotation_z(0.7)
    world_from_camera[:3, 3] = [0.1, -0.3, 0.2]
    depth = np.full((3, 5), 1.5)
    points = unproject_depth(depth, INTRINSICS, world_from_camera)
    assert np.allclose(camera_depth(points, invert_pose(world_from_camera)), depth)


def test_from_depth_maps_builds_consistent_views():
    views = [View("a", "a.jpg", ViewKind.TOP_DOWN), View("b", "b.jpg", ViewKind.SIDE)]
    pose = np.tile(np.eye(4)[:3], (2, 1, 1))
    pose[1, 2, 3] = 1.0
    reconstruction = from_depth_maps(
        views,
        crop_boxes=[(0, 0, 5, 3), (0, 0, 5, 3)],
        depth=np.ones((2, 3, 5)),
        confidence=np.ones((2, 3, 5)),
        camera_from_world=pose,
        intrinsics=np.tile(INTRINSICS, (2, 1, 1)),
    )
    assert reconstruction.view("b").points[1, 2, 2] == 0.0
    assert np.allclose(reconstruction.camera_centers[1], [0, 0, -1])


def test_resample_to_view_honors_the_crop_box():
    view = ReconstructedView(
        view_id="a",
        points=np.zeros((2, 2, 3)),
        depth=np.zeros((2, 2)),
        confidence=np.zeros((2, 2)),
        world_from_camera=np.eye(4),
        crop_box=(4, 0, 8, 4),
    )
    image = np.zeros((4, 12), dtype=bool)
    image[:, :6] = True
    assert resample_to_view(image, view).tolist() == [[True, False], [True, False]]


def test_reliable_pixels_reach_the_quantile_and_have_a_reading():
    view = ReconstructedView(
        view_id="a",
        points=np.zeros((2, 2, 3)),
        depth=np.zeros((2, 2)),
        confidence=np.array([[0.0, 1.0], [2.0, 3.0]]),
        world_from_camera=np.eye(4),
        crop_box=(0, 0, 2, 2),
    )
    assert reliable_pixels(view, 0.5).tolist() == [[False, False], [True, True]]
    # At quantile 0 every pixel reaches it, and the one without a reading still does not count.
    assert reliable_pixels(view, 0.0).tolist() == [[False, True], [True, True]]
