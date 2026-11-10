"""Save each capture's Top-down View geometry and masks on the depth grid, for study.py.

    python scripts/table_support/save_geometry.py --captures CAPTURES \
        --cache runs/capture_trial/cache --out runs/capture_geometry

Reads foods.csv as scripts/capture_trial.py does and shares its mask cache. Writes one .npz per
Dish: the Top-down View's points in meters with the card's scale applied, their confidence, every
View's camera center, and the food, Vessel and card masks sampled on the depth grid. A Dish with no
food on its Top-down View is left out.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from weighealthy.data.captures import load_capture
from weighealthy.pipeline import PipelineConfig
from weighealthy.pipeline.build import build_anchor
from weighealthy.pipeline.cache import StageCache, stage_key
from weighealthy.recognition.given import GivenFoods
from weighealthy.reconstruction import build_reconstructor
from weighealthy.reconstruction.geometry import resample_to_view
from weighealthy.segmentation.sam3 import Sam3Segmenter

TOP_VIEW = "top"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/capture_mcard.yaml"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = PipelineConfig.from_yaml(args.config)
    names: dict[str, list[str]] = defaultdict(list)
    with open(args.captures / "foods.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            names[row["dish_id"]] += row["names"].split(";")
    segmenter = Sam3Segmenter(
        config.segmenter.model, args.device, config.segmenter.threshold, config.segmenter.split
    )
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, args.device
    )
    anchor = build_anchor(config.scale)
    cache = StageCache(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)

    for dish_id, given in names.items():
        dish = load_capture(args.captures / dish_id)
        food_names = GivenFoods(given).names
        masks = cache.masks(
            dish_id,
            stage_key(
                model=config.segmenter.cache_key(),
                names=food_names,
                views=[view.id for view in dish.views],
                card=True,
            ),
            lambda dish=dish, food_names=food_names: {
                view.id: segmenter.segment(view, food_names, True) for view in dish.views
            },
        )
        top_masks = masks[TOP_VIEW]
        if not top_masks.foods:
            print(dish_id, "has no food on its Top-down View", flush=True)
            continue
        reconstruction = reconstructor.reconstruct(dish.views)
        scale = anchor.meters_per_unit(reconstruction, masks)
        top = reconstruction.view(TOP_VIEW)
        empty = np.zeros(top.depth.shape, dtype=bool)
        np.savez_compressed(
            args.out / f"{dish_id}.npz",
            points=(top.points * scale).astype(np.float32),
            confidence=top.confidence.astype(np.float32),
            world_from_camera=top.world_from_camera,
            camera_centers=reconstruction.camera_centers * scale,
            food_names=np.array(list(top_masks.foods)),
            food_masks=np.stack([resample_to_view(m, top) for m in top_masks.foods.values()]),
            vessel=resample_to_view(top_masks.vessel, top)
            if top_masks.vessel is not None
            else empty,
            card=resample_to_view(top_masks.card, top) if top_masks.card is not None else empty,
        )
        print(dish_id, top.depth.shape, round(scale, 4), flush=True)
    print("GEOMETRY_DONE")


if __name__ == "__main__":
    main()
