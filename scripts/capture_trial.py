"""Measure captured Dishes with their foods named, at several confidence quantiles.

    python scripts/capture_trial.py --captures CAPTURES --out runs/capture_trial

Reads foods.csv as prepare_food_calibration_test.py writes it and names each food for the
pipeline, so recognition plays no part. Segmentation runs once per Dish and is cached in
<out>/cache; the rest of the pipeline runs once per quantile. Writes one JSON line per Dish and
quantile to <out>/rows.jsonl. Then prints, per set and quantile, the mass error against the
weighed totals and the share of the food's pixels on the Top-down View that the confidence filter
keeps, and each food's volume and mass at the first quantile. A Dish that fails counts as 0 g.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from weighealthy.data.captures import load_capture
from weighealthy.domain import DishError
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import Pipeline, PipelineConfig, PipelineResult
from weighealthy.pipeline.build import build_anchor
from weighealthy.pipeline.cache import StageCache
from weighealthy.recognition.given import GivenFoods
from weighealthy.reconstruction import build_reconstructor
from weighealthy.reconstruction.focal import KnownFocalLength
from weighealthy.reconstruction.geometry import resample_to_view
from weighealthy.segmentation.sam3 import Sam3Segmenter

TOP_VIEW = "top"
CLOSE_G = 20.0


@dataclass(frozen=True)
class WeighedFood:
    set: str
    food: str
    grams: float
    names: tuple[str, ...]


def read_foods(path: Path) -> dict[str, list[WeighedFood]]:
    foods: dict[str, list[WeighedFood]] = defaultdict(list)
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            names = tuple(name.strip().lower() for name in row["names"].split(";"))
            foods[row["dish_id"]].append(
                WeighedFood(row["set"], row["food"], float(row["grams"]), names)
            )
    return foods


def kept_share(result: PipelineResult, quantile: float) -> float | None:
    """Share of the food's pixels on the Top-down View that pass the confidence filter."""
    masks = result.masks.get(TOP_VIEW)
    if masks is None or not masks.foods:
        return None
    view = result.reconstruction.view(TOP_VIEW)
    food = np.any([resample_to_view(mask, view) for mask in masks.foods.values()], axis=0)
    kept = (view.confidence >= np.quantile(view.confidence, quantile)) & (view.confidence > 0)
    return float(kept[food].mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/capture_mcard.yaml"))
    parser.add_argument("--quantiles", default="0,0.05,0.1,0.25,0.5")
    parser.add_argument("--skip", action="append", default=[], help="A Dish ID to leave out.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = PipelineConfig.from_yaml(args.config)
    quantiles = [float(value) for value in args.quantiles.split(",")]
    foods = read_foods(args.captures / "foods.csv")
    segmenter = Sam3Segmenter(
        config.segmenter.model, args.device, config.segmenter.threshold, config.segmenter.split
    )
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, args.device
    )
    if config.reconstructor.known_focal_length:
        reconstructor = KnownFocalLength(reconstructor)
    anchor = build_anchor(config.scale)
    table = FoodTable.load(config.estimation.densities)
    cache = StageCache(args.out / "cache")

    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "rows.jsonl", "w") as handle:
        for dish_id, weighed in foods.items():
            if dish_id in args.skip:
                continue
            dish = load_capture(
                args.captures / dish_id,
                include_top_down=config.views.top_down,
                include_side=config.views.side_count != 0,
            )
            given = GivenFoods(name for food in weighed for name in food.names)
            for quantile in quantiles:
                pipeline = Pipeline(
                    recognizer=given,
                    segmenter=segmenter,
                    reconstructor=reconstructor,
                    anchor=anchor,
                    table=table,
                    cell_size_m=config.estimation.cell_size_m,
                    confidence_quantile=quantile,
                    find_card=config.scale.anchor == "card",
                    cache=cache,
                    recognizer_key=json.dumps({"given": given.names}),
                    segmenter_key=config.segmenter.cache_key(),
                )
                row = {
                    "dish_id": dish_id,
                    "set": weighed[0].set,
                    "quantile": quantile,
                    "true_g": sum(food.grams for food in weighed),
                    "mass_g": 0.0,
                    "kept": None,
                    "error": "",
                    "foods": [],
                }
                try:
                    result = pipeline.run(dish)
                except DishError as error:
                    row["error"] = repr(error)
                else:
                    measured = {item.label.name: item for item in result.estimate.foods}
                    row["mass_g"] = result.estimate.mass_g
                    row["kept"] = kept_share(result, quantile)
                    row["foods"] = [
                        {
                            "food": food.food,
                            "true_g": food.grams,
                            "volume_ml": sum(
                                measured[name].volume_ml for name in food.names if name in measured
                            ),
                            "mass_g": sum(
                                measured[name].mass_g for name in food.names if name in measured
                            ),
                        }
                        for food in weighed
                    ]
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            print(dish_id, [round(r["mass_g"]) for r in rows[-len(quantiles) :]], flush=True)

    header = ("set", "quantile", "Dishes", "MAE g", "bias g", "median", "within 20 g", "food kept")
    print(
        "\n" + f"{header[0]:12} " + " ".join(f"{name:>{max(len(name), 6)}}" for name in header[1:])
    )
    for name in dict.fromkeys(row["set"] for row in rows):
        for quantile in quantiles:
            part = [row for row in rows if row["set"] == name and row["quantile"] == quantile]
            error = np.array([row["mass_g"] - row["true_g"] for row in part])
            kept = [row["kept"] for row in part if row["kept"] is not None]
            close = f"{int(np.sum(np.abs(error) <= CLOSE_G))}/{len(part)}"
            print(
                f"{name:12} {quantile:8.2f} {len(part):6d} {np.abs(error).mean():6.1f} "
                f"{error.mean():+6.1f} {np.median(np.abs(error)):6.1f} {close:>11} "
                f"{np.mean(kept) if kept else float('nan'):9.0%}"
            )

    print(f"\nEach food at quantile {quantiles[0]:g}:")
    print(f"{'Dish':46} {'food':24} {'ml':>5} {'g/ml':>5} {'g':>5} {'true g':>6}")
    for row in rows:
        if row["quantile"] != quantiles[0]:
            continue
        for food in row["foods"]:
            density = food["mass_g"] / food["volume_ml"] if food["volume_ml"] else float("nan")
            print(
                f"{row['dish_id'][:46]:46} {food['food'][:24]:24} {food['volume_ml']:5.0f} "
                f"{density:5.2f} {food['mass_g']:5.0f} {food['true_g']:6.1f}"
            )
    print("TRIAL_DONE")


if __name__ == "__main__":
    main()
