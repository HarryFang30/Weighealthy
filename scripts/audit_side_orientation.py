"""Report whether side cameras were upright, by Dish date, using reconstructed camera poses.

A camera is upright when its up axis points the same way as the Rig axis, which runs from the
scene toward the ring of cameras above it. Prints one line per Dish with a value per camera:
positive means upright, negative means upside down.

Usage: python scripts/audit_side_orientation.py DATA_ROOT VIEWS_ROOT [--limit 60]
           [--since TIMESTAMP] [--until TIMESTAMP]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit
from weighealthy.data.side_views import extract_side_views
from weighealthy.domain import Reconstruction
from weighealthy.reconstruction import build_reconstructor


def camera_alignment(reconstruction: Reconstruction) -> dict[str, float]:
    points = np.concatenate(
        [
            view.points[view.confidence >= np.median(view.confidence)]
            for view in reconstruction.views
        ]
    )
    axis = reconstruction.camera_centers.mean(axis=0) - np.median(points, axis=0)
    axis /= np.linalg.norm(axis)

    by_camera: dict[str, list[float]] = defaultdict(list)
    for view in reconstruction.views:
        up = -view.world_from_camera[:3, 1]
        by_camera[view.view_id[0]].append(float(up @ axis))
    return {camera: float(np.mean(values)) for camera, values in sorted(by_camera.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("views_root", type=Path)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--since", type=int, default=0)
    parser.add_argument("--until", type=int, default=2**62)
    parser.add_argument("--model", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    dataset = Nutrition5k(args.data_root)
    dish_ids = [
        dish_id
        for dish_id in sorted(dataset.split(OfficialSplit.RGB_TRAIN))
        if len(dataset.available_cameras(dish_id)) == 4
        and args.since <= int(dish_id.removeprefix("dish_")) <= args.until
    ]
    step = max(1, len(dish_ids) // args.limit)
    reconstructor = build_reconstructor("vggt", args.model, args.device)

    for dish_id in dish_ids[::step]:
        videos = {c: dataset.side_video(dish_id, c) for c in dataset.available_cameras(dish_id)}
        output_dir = args.views_root / "orientation_audit" / dish_id
        views = extract_side_views(videos, 8, output_dir, upside_down=False)
        alignment = camera_alignment(reconstructor.reconstruct(views))
        date = datetime.fromtimestamp(int(dish_id.removeprefix("dish_")), UTC).date()
        cameras = " ".join(f"{camera}={value:+.2f}" for camera, value in alignment.items())
        print(f"{dish_id} {date} {cameras}", flush=True)


if __name__ == "__main__":
    main()
