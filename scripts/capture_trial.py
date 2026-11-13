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
import json
from pathlib import Path

import numpy as np

from weighealthy.data.captures import load_capture, load_weighed_foods
from weighealthy.domain import DishError
from weighealthy.pipeline import PipelineConfig, PipelineResult
from weighealthy.pipeline.build import build_pipeline
from weighealthy.reconstruction.geometry import reliable_pixels, resample_to_view

REPO = Path(__file__).resolve().parents[1]
TOP_VIEW = "top"
CLOSE_G = 20.0


def kept_share(result: PipelineResult, quantile: float) -> float | None:
    """Share of the food's pixels on the Top-down View that pass the confidence filter."""
    masks = result.masks.get(TOP_VIEW)
    if masks is None or not masks.foods:
        return None
    view = result.reconstruction.view(TOP_VIEW)
    food = np.any([resample_to_view(mask, view) for mask in masks.foods.values()], axis=0)
    return float(reliable_pixels(view, quantile)[food].mean())


def measure(args: argparse.Namespace, quantiles: list[float]) -> list[dict]:
    """Measure each Dish at each quantile, writing one row per pair as it is found."""
    config = PipelineConfig.from_yaml(args.config)
    foods = load_weighed_foods(args.captures)
    loaded = build_pipeline(config, args.device, cache_dir=args.out / "cache", recognize=False)

    rows = []
    with open(args.out / "rows.jsonl", "w") as handle:
        for dish_id, weighed in foods.items():
            if dish_id in args.skip:
                continue
            dish = load_capture(args.captures / dish_id, config.views.spec())
            named = loaded.with_foods(name for food in weighed for name in food.names)
            for quantile in quantiles:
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
                    result = named.with_confidence_quantile(quantile).run(dish)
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
    return rows


def report(rows: list[dict], quantiles: list[float]) -> None:
    """Print the mass error per set and quantile, then each food at the first quantile."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "capture_mcard.yaml")
    parser.add_argument("--quantiles", default="0,0.05,0.1,0.25,0.5")
    parser.add_argument("--skip", action="append", default=[], help="A Dish ID to leave out.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    quantiles = [float(value) for value in args.quantiles.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    report(measure(args, quantiles), quantiles)


if __name__ == "__main__":
    main()
