import av
import numpy as np
from PIL import Image

from weighealthy.data.side_views import (
    cumulative_motion,
    decode_frames,
    extract_side_views,
    frames_at_motion,
    is_smeared,
    sweep_fractions,
)
from weighealthy.domain import ViewKind


def _textured_image(shift: int = 0, size: tuple[int, int] = (180, 320)) -> np.ndarray:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (size[0] // 4, size[1] // 4, 3), dtype=np.uint8)
    image = np.asarray(Image.fromarray(noise).resize((size[1], size[0]), Image.BILINEAR))
    return np.roll(image, shift, axis=1)


def _write_h264(path, frames: list[np.ndarray]) -> None:
    with av.open(str(path), mode="w", format="h264") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_decode_drops_the_final_frame(tmp_path):
    path = tmp_path / "camera_A.h264"
    _write_h264(path, [_textured_image(shift) for shift in range(0, 60, 10)])
    frames = decode_frames(path)
    assert len(frames) == 5
    assert frames[0].shape == (180, 320, 3)


def test_is_smeared_flags_vertical_streaks():
    clean = _textured_image()
    smeared = clean.copy()
    smeared[130:] = smeared[130]
    assert is_smeared(smeared)
    assert not is_smeared(clean)


def test_motion_selection_skips_the_static_start():
    still = [_textured_image()] * 5
    moving = [_textured_image(shift) for shift in range(8, 48, 8)]
    motion = cumulative_motion(still + moving)
    assert motion[4] < 0.05
    assert motion[-1] == 1.0
    assert frames_at_motion(motion, [0.5])[0] >= 5


def test_sweep_fractions_spread_views_evenly():
    assert sweep_fractions(4, 4) == [0.5]
    assert sweep_fractions(8, 4) == [0.25, 0.75]
    assert sweep_fractions(16, 4) == [0.125, 0.375, 0.625, 0.875]


def test_extract_side_views_writes_requested_count_and_rotates(tmp_path):
    frames = [_textured_image(shift) for shift in range(0, 90, 10)]
    videos = {}
    for camera in "AB":
        videos[camera] = tmp_path / f"camera_{camera}.h264"
        _write_h264(videos[camera], frames)

    views = extract_side_views(videos, 4, tmp_path / "views", upside_down=True)

    assert len(views) == 4
    assert {view.kind for view in views} == {ViewKind.SIDE}
    assert all(view.path.exists() for view in views)
    assert views[0].id.startswith("A_")
