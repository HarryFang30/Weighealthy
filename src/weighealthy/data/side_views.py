"""Turn Nutrition5k side videos into Side Views spread evenly around the Dish.

The four cameras each sweep 90 degrees, but they barely move during the first half of a video.
Frames are therefore chosen by accumulated image motion rather than by frame index.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

from weighealthy.domain import View, ViewKind

FLOW_SIZE = (320, 180)
SMEAR_RATIO = 0.25
SMEAR_REGION_START = 0.7


def decode_frames(video_path: Path) -> list[np.ndarray]:
    """Decode a raw H.264 stream into RGB frames, dropping the last one.

    Files often end mid-frame, which leaves the final frame smeared.
    """
    frames: list[np.ndarray] = []
    with av.open(str(video_path), format="h264") as container:
        for packet in container.demux(video=0):
            try:
                frames.extend(frame.to_ndarray(format="rgb24") for frame in packet.decode())
            except av.error.InvalidDataError:
                continue
    return frames[:-1]


def is_smeared(frame: np.ndarray) -> bool:
    """Detect decode damage: lost macroblocks repeat downward as vertical streaks."""
    gray = np.asarray(Image.fromarray(frame).convert("L").resize(FLOW_SIZE), dtype=np.float32)
    bottom = gray[int(SMEAR_REGION_START * gray.shape[0]) :]
    vertical_detail = np.abs(np.diff(bottom, axis=0)).mean()
    horizontal_detail = np.abs(np.diff(bottom, axis=1)).mean()
    return bool(vertical_detail < SMEAR_RATIO * horizontal_detail)


def cumulative_motion(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Return accumulated optical flow at each frame, normalized to end at 1."""
    grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), FLOW_SIZE) for f in frames]
    steps = [0.0]
    for previous, current in zip(grays, grays[1:], strict=False):
        flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        steps.append(float(np.median(np.hypot(flow[..., 0], flow[..., 1]))))
    motion = np.cumsum(steps)
    return motion / motion[-1] if motion[-1] > 0 else np.linspace(0.0, 1.0, len(frames))


def frames_at_motion(motion: np.ndarray, fractions: Sequence[float]) -> list[int]:
    """Return the frame index closest to each fraction of the total motion."""
    return [int(np.argmin(np.abs(motion - fraction))) for fraction in fractions]


def sweep_fractions(view_count: int, camera_count: int) -> list[float]:
    """Fractions of a sweep to sample per camera so views spread evenly over all azimuths."""
    per_camera = math.ceil(view_count / camera_count)
    return [(index + 0.5) / per_camera for index in range(per_camera)]


def extract_side_views(
    video_paths: dict[str, Path],
    view_count: int,
    output_dir: Path,
    upside_down: bool,
) -> list[View]:
    """Select frames from each camera video and write them as upright JPEG Views."""
    fractions = sweep_fractions(view_count, len(video_paths))
    output_dir.mkdir(parents=True, exist_ok=True)
    views: list[View] = []
    for camera, video_path in sorted(video_paths.items()):
        frames = [frame for frame in decode_frames(video_path) if not is_smeared(frame)]
        for index in dict.fromkeys(frames_at_motion(cumulative_motion(frames), fractions)):
            image = Image.fromarray(frames[index])
            if upside_down:
                image = image.rotate(180)
            path = output_dir / f"{camera}_{index:03d}.jpg"
            image.save(path, quality=95)
            views.append(View(id=path.stem, path=path, kind=ViewKind.SIDE))
    return views
