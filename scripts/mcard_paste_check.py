"""Check the MCard anchor and the focal length correction with true-size cards on Nutrition5k.

For each Dish of a finished nine-View run, a true-size card is pasted flat onto table or Vessel
surface in the Top-down View, away from food, sized by the sensor's depth where it lies, and only
where that surface is flat. The card is then found by SAM 3 and measured in three geometries:

- omega9: VGGT-Omega with the 8 Side Views, measured from every View's points;
- omega9top: the same Reconstruction, measured from the Top-down View's points;
- vggt1: VGGT-1B with the Top-down View alone.

Each geometry is scaled by the card with and without the known focal length correction, and
compared with the sensor's Food Volume and, through the given densities, with the true mass.
Names and masks come from the run's stage cache. Writes one JSON line per Dish and prints medians.

Usage: python scripts/mcard_paste_check.py DATA_ROOT RUN_DIR CACHE VIEWS_ROOT DENSITIES OUTPUT
           [--models DIR] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from weighealthy.data.nutrition5k import (
    SENSOR_FOCAL_PX,
    Nutrition5k,
    load_sensor_depth,
)
from weighealthy.domain import View, ViewKind, ViewMasks
from weighealthy.estimation.food_table import FoodTable
from weighealthy.estimation.points import CONFIDENCE_QUANTILE, collect_points
from weighealthy.estimation.support import fit_dish_frame, fit_support_surface, settle_under_food
from weighealthy.estimation.volume import CELL_SIZE_M, integrate_food_volumes
from weighealthy.experiments.calibration import Calibration
from weighealthy.experiments.reconstruction_benchmark import compare_depth
from weighealthy.pipeline.cache import StageCache, stage_key
from weighealthy.pipeline.config import PipelineConfig
from weighealthy.recognition.vocabulary import Vocabulary
from weighealthy.reconstruction import build_reconstructor
from weighealthy.reconstruction.focal import correct_focal_length
from weighealthy.reconstruction.geometry import resample_to_view, view_focal_length
from weighealthy.reconstruction.images import crop_to_common_aspect
from weighealthy.reconstruction.sensor import SensorDepthReconstructor
from weighealthy.scale import CardAnchor, ScaleError
from weighealthy.scale.card import CARD_LENGTH_M, CARD_WIDTH_M
from weighealthy.segmentation.sam3 import Sam3Segmenter

CONFIG = Path(__file__).parents[1] / "configs" / "multi_view_omega_fused.yaml"
FOOD_CLEARANCE_PX = 10
CROP_MARGIN_PX = 8
MAX_RELIEF_M = 0.004
MIN_READINGS = 0.5
PLACEMENT_TRIES = 50
GEOMETRIES = ("omega9", "omega9top", "vggt1")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("data_root", "run_dir", "cache", "views_root", "densities", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--models", type=Path, default=Path(os.environ.get("WEIGHEALTHY_MODELS", "models"))
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = PipelineConfig.from_yaml(CONFIG)
    cache = StageCache(args.cache)
    table = FoodTable.load().with_densities(Calibration.load(args.densities).densities)
    dataset = Nutrition5k(args.data_root)
    labels = dataset.labels()
    segmenter = Sam3Segmenter(str(args.models / "sam3"), "cuda")
    omega = build_reconstructor("vggt_omega", str(args.models / "VGGT-Omega/vggt_omega_1b_512.pt"))
    vggt = build_reconstructor("vggt", str(args.models / "VGGT-1B"))
    keys = (config.recognizer.model_dump_json(), config.segmenter.cache_key())
    rng = np.random.default_rng(0)
    args.output.mkdir(parents=True, exist_ok=True)

    (args.output / "rows.jsonl").write_text("")
    rows, skipped = [], {}
    for dish_id in _finished_dishes(args.run_dir)[: args.limit]:
        dish = dataset.dish(dish_id, config.views.spec(), args.views_root)
        view_ids = [view.id for view in dish.views]
        names = cache.food_names(dish_id, stage_key(model=keys[0], views=view_ids), _missing)
        masks = cache.masks(
            dish_id, stage_key(model=keys[1], names=names, views=view_ids, card=False), _missing
        )
        sensor_depth = load_sensor_depth(dataset.top_down_depth(dish_id))
        placed = _place_card(dish, masks["top"], sensor_depth, rng)
        if isinstance(placed, str):
            skipped[placed] = skipped.get(placed, 0) + 1
            continue
        card, corner = placed

        image = Image.open(dish.views[0].path).convert("RGBA")
        image.alpha_composite(card, corner)
        path = args.output / "images" / f"{dish_id}.jpg"
        path.parent.mkdir(exist_ok=True)
        image.convert("RGB").save(path, quality=95)
        pasted = View("top", path, ViewKind.TOP_DOWN, SENSOR_FOCAL_PX)
        found = segmenter.segment(pasted, names, find_card=True).card
        truth = np.zeros(sensor_depth.shape, dtype=bool)
        truth[corner[1] : corner[1] + card.height, corner[0] : corner[0] + card.width] = True

        row = {"dish_id": dish_id, "truth_g": labels[dish_id].mass_g, "iou": _iou(found, truth)}
        reference = SensorDepthReconstructor().reconstruct([dish.views[0]])
        _measure_into(
            row, "sensor", reference, {"top": masks["top"]}, 1.0, table, CONFIDENCE_QUANTILE
        )
        with_card = masks | {"top": replace(masks["top"], card=found)}
        top_down = {view_id: ViewMasks(foods={}) for view_id in with_card} | {
            "top": with_card["top"]
        }
        quantile = config.estimation.confidence_quantile
        views = [pasted, *dish.views[1:]]
        nine_views = omega.reconstruct(views)
        # (Reconstruction, its Views, masks for the card, masks for the points, confidence quantile)
        setups = {
            "omega9": (nine_views, views, with_card, with_card, quantile),
            "omega9top": (nine_views, views, with_card, top_down, quantile),
            "vggt1": (
                vggt.reconstruct([pasted]),
                [pasted],
                top_down,
                top_down,
                CONFIDENCE_QUANTILE,
            ),
        }
        for geometry, (reconstruction, used, anchor_masks, measured, level) in setups.items():
            width_truth, focal_ratio = _width_truth(reconstruction, sensor_depth)
            row[f"{geometry}_focal_ratio"] = focal_ratio
            for variant, corrected in (("corner", False), ("corner_focal", True)):
                key = f"{geometry}_{variant}"
                shaped = correct_focal_length(reconstruction, used) if corrected else reconstruction
                try:
                    scale = CardAnchor().meters_per_unit(shaped, anchor_masks)
                except ScaleError:
                    continue
                # After the correction, widths follow the depth scale.
                row[f"{key}_card_ratio"] = scale / (
                    width_truth / focal_ratio if corrected else width_truth
                )
                _measure_into(row, key, shaped, measured, scale, table, level)
        rows.append(row)
        with open(args.output / "rows.jsonl", "a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))

    print("Skipped:", skipped)
    _summarize(rows)


def _finished_dishes(run_dir: Path) -> list[str]:
    dish_ids = []
    for shard in sorted(run_dir.glob("predictions*.jsonl")):
        for line in shard.read_text().splitlines():
            record = json.loads(line)
            if not record["failed"]:
                dish_ids.append(record["dish_id"])
    return sorted(dish_ids)


def _missing():
    raise LookupError("The stage cache lacks this Dish.")


def _place_card(dish, top_masks, sensor_depth, rng):
    """Return the card image and its top-left pixel, or the reason no flat spot was found."""
    left, upper, right, lower = crop_to_common_aspect(dish.views).crop_boxes[0]
    food = np.logical_or.reduce(list(top_masks.foods.values()))
    inside = np.zeros(sensor_depth.shape, dtype=bool)
    inside[
        upper + CROP_MARGIN_PX : lower - CROP_MARGIN_PX,
        left + CROP_MARGIN_PX : right - CROP_MARGIN_PX,
    ] = True
    free = ~ndimage.binary_dilation(food, iterations=FOOD_CLEARANCE_PX) & inside
    valid = sensor_depth > 0
    if not (free & valid).any():
        return "no free surface"
    # Search with the card for a near surface, the largest it can be, then size it where it lands.
    near = float(np.percentile(sensor_depth[free & valid], 10))
    for tall in (False, True):
        long_px, short_px = _card_pixels(near)
        size = (long_px + 8, short_px + 8) if tall else (short_px + 8, long_px + 8)
        rows, columns = _box_centers(free, *size)
        if len(rows):
            break
    else:
        return "card does not fit"

    reasons = []
    for pick in rng.permutation(len(rows))[:PLACEMENT_TRIES]:
        row, column = int(rows[pick]), int(columns[pick])
        half = (size[0] - 8) // 2, (size[1] - 8) // 2
        window = sensor_depth[row - half[0] : row + half[0], column - half[1] : column + half[1]]
        if (window > 0).mean() < MIN_READINGS:
            reasons.append("few depth readings under the card")
            continue
        long_px, short_px = _card_pixels(float(np.median(window[window > 0])))
        height, width = (long_px, short_px) if tall else (short_px, long_px)
        corner = (column - width // 2, row - height // 2)
        under = (slice(corner[1], corner[1] + height), slice(corner[0], corner[0] + width))
        if not free[under].all():
            reasons.append("card does not fit")
        elif _relief(sensor_depth[under]) > MAX_RELIEF_M:
            reasons.append("surface under the card is not flat")
        else:
            card = _card_image(long_px, short_px, rng)
            return (card.rotate(90, expand=True) if tall else card), corner
    return max(set(reasons), key=reasons.count)


def _card_pixels(depth_m: float) -> tuple[int, int]:
    return (
        int(round(SENSOR_FOCAL_PX * CARD_LENGTH_M / depth_m)),
        int(round(SENSOR_FOCAL_PX * CARD_WIDTH_M / depth_m)),
    )


def _box_centers(free: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Centers of the height by width boxes wholly inside free, from an integral image."""
    blocked = np.pad((~free).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = (
        blocked[height:, width:]
        - blocked[:-height, width:]
        - blocked[height:, :-width]
        + blocked[:-height, :-width]
    )
    rows, columns = np.nonzero(sums == 0)
    return rows + height // 2, columns + width // 2


def _relief(depth: np.ndarray) -> float:
    """Spread of depth readings around a fitted plane, whose inverse depth is linear in pixels."""
    rows, columns = np.nonzero(depth > 0)
    readings = depth[rows, columns]
    if len(readings) < 3:
        return float("inf")
    design = np.column_stack([columns, rows, np.ones(len(readings))])
    plane, *_ = np.linalg.lstsq(design, 1 / readings, rcond=None)
    residual = readings - 1 / (design @ plane)
    return float(np.percentile(residual, 90) - np.percentile(residual, 10))


def _card_image(long_px: int, short_px: int, rng) -> Image.Image:
    """A plain card face: a colored body with a stripe, text lines and a chip."""
    card = Image.new("RGBA", (long_px, short_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    body = (*(int(c) for c in rng.integers(40, 220, 3)), 255)
    draw.rounded_rectangle(
        (0, 0, long_px - 1, short_px - 1), radius=max(3, long_px // 24), fill=body
    )
    draw.rectangle(
        (0, short_px // 5, long_px, short_px // 5 + short_px // 6), fill=(30, 30, 40, 255)
    )
    for line in range(3):
        y = short_px // 2 + line * short_px // 9
        draw.rectangle(
            (long_px // 10, y, long_px // 2, y + max(1, short_px // 30)), fill=(240, 240, 240, 255)
        )
    chip = (long_px * 2 // 3, short_px // 2, long_px * 9 // 10, short_px * 5 // 6)
    draw.rounded_rectangle(chip, radius=2, fill=(220, 190, 90, 255))
    return card


def _iou(found: np.ndarray | None, truth: np.ndarray) -> float:
    if found is None:
        return 0.0
    return float((found & truth).sum() / (found | truth).sum())


def _width_truth(reconstruction, sensor_depth) -> tuple[float, float]:
    """Return the scale a perfect card would give, and the focal length ratio it includes."""
    top = reconstruction.view("top")
    focal_est = view_focal_length(top)
    focal_true = SENSOR_FOCAL_PX * top.depth.shape[1] / (top.crop_box[2] - top.crop_box[0])
    depth_scale = compare_depth(
        top.depth, resample_to_view(sensor_depth, top), focal_est, focal_true
    )["scale"]
    return depth_scale * focal_est / focal_true, focal_est / focal_true


def _measure_into(row, key, reconstruction, masks, meters_per_unit, table, quantile) -> None:
    """Add Food Volume, mass and the footprint of cells holding food points to the row."""
    try:
        points = collect_points(reconstruction, masks, meters_per_unit, quantile)
        frame = fit_dish_frame(points.support, points.camera_centers)
        local = {name: frame.to_local(found) for name, found in points.foods.items()}
        surface = settle_under_food(
            fit_support_surface(frame.to_local(points.support), local.values()), local.values()
        )
        volumes = integrate_food_volumes(local, surface)
    except Exception as error:  # One geometry's failure must not stop the Dish.
        row[f"{key}_error"] = repr(error)
        return
    vocabulary = Vocabulary(table.names)
    cell = CELL_SIZE_M
    every = np.concatenate([found for found in local.values() if len(found)])
    _, counts = np.unique(
        np.floor(every[:, :2] / cell).astype(np.int64), axis=0, return_counts=True
    )
    row[f"{key}_ml"] = sum(volumes.values())
    row[f"{key}_g"] = sum(
        volume * table.record(vocabulary.match(name)).density_g_per_ml
        for name, volume in volumes.items()
    )
    row[f"{key}_cm2"] = float((counts >= 2).sum() * cell**2 * 1e4)


def _summarize(rows: list[dict]) -> None:
    print(f"Dishes: {len(rows)}, card IoU median {np.median([r['iou'] for r in rows]):.3f}")
    for geometry in GEOMETRIES:
        ratios = [r[f"{geometry}_focal_ratio"] for r in rows]
        print(f"{geometry}: focal length ratio median {np.median(ratios):.3f}")
        for variant in ("corner", "corner_focal"):
            key = f"{geometry}_{variant}"
            both = [r for r in rows if f"{key}_g" in r and r.get("sensor_ml", 0) > 1]
            if not both:
                continue
            card = np.median([r[f"{key}_card_ratio"] for r in both])
            volume = np.median([r[f"{key}_ml"] / r["sensor_ml"] for r in both])
            error = np.mean([abs(r[f"{key}_g"] - r["truth_g"]) for r in both])
            sensor = np.mean([abs(r["sensor_g"] - r["truth_g"]) for r in both])
            print(
                f"  {variant}: n={len(both)}, card/width truth {card:.3f}, volume/sensor "
                f"{volume:.2f}, mass error {error:.1f} g (sensor {sensor:.1f} g)"
            )


if __name__ == "__main__":
    main()
