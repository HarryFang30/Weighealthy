"""Score the recognizer comparison: what each recognizer names, and the mass that follows.

Mass uses densities fitted per Menu Item on the depth sensor's volumes of the Nutrition5k fit
Dishes, so every recognizer is measured with one density table. Nutrition5k Dishes carry a
perfect card and nothing else is fitted. OmniFood8K plates get one factor per recognizer, fitted
on configs/omnifood8k_calibration.txt and applied to the 400 in configs/omnifood8k_validation.txt.
A Dish whose recognizer failed or named nothing counts as 0 g.

    python scripts/score_recognizers.py --runs /workspace/runs/recognition/compare
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from weighealthy.data.nutrition5k import Nutrition5k
from weighealthy.data.omnifood8k import OmniFood8K, dish_entries, dish_names
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.calibration import fit_item_densities
from weighealthy.experiments.recognition import naming_score, plate_dishes, visible_items
from weighealthy.experiments.runner import load_records
from weighealthy.recognition.menu import MenuItems
from weighealthy.recognition.vocabulary import Vocabulary

RUNS = Path(os.environ.get("WEIGHEALTHY_RUNS", "/workspace/runs"))
DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "/workspace/datasets"))
ORDER = ["free", "menu", "tuned", "truth"]


def load_rows(runs: Path) -> dict[str, dict[str, dict]]:
    rows: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(runs.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            merged = rows[row["dataset"]].setdefault(row["dish_id"], {"variants": {}, "errors": {}})
            merged["variants"].update(row["variants"])
            merged["errors"].update(row["errors"])
    return rows


def lad_factor(predicted: np.ndarray, truth: np.ndarray) -> float:
    """The factor f minimizing sum |f * predicted - truth|: a weighted median of the ratios."""
    keep = predicted > 0
    ratios, weights = truth[keep] / predicted[keep], predicted[keep]
    order = np.argsort(ratios)
    cumulative = np.cumsum(weights[order])
    return float(ratios[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def mass_metrics(estimate: np.ndarray, truth: np.ndarray) -> dict:
    error = estimate - truth
    relative = np.abs(error) / truth
    return {
        "MAE g": round(float(np.mean(np.abs(error))), 1),
        "bias g": round(float(np.mean(error)), 1),
        "median |err|": f"{np.median(relative):.1%}",
        "within 20%": f"{np.mean(relative <= 0.2):.0%}",
    }


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0) -> str:
    """Mean of a - b with a 95% bootstrap interval."""
    d = a - b
    draws = d[np.random.default_rng(seed).integers(0, len(d), (4000, len(d)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return f"{d.mean():+.1f} g ({low:+.1f} to {high:+.1f})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()

    table = FoodTable.load()
    sensor_table = FoodTable.load("sensor")
    items = MenuItems.load(table.names)
    vocabulary = Vocabulary(table.names)
    names_of = dish_names()
    entry_of_dish = {names_of[i]: entry for i, entry in dish_entries().items()}
    item_set = set(items.items)
    n5k_labels = Nutrition5k(DATA / "nutrition5k").labels()
    densities = fit_item_densities(
        load_records(RUNS / "nutrition5k/bowl/sensor_depth_fit"), n5k_labels, items.item_of, table
    )

    def item_of(name: str) -> str:
        if name in entry_of_dish:
            return items.item(entry_of_dish[name])
        if name in item_set:
            return name
        return items.item(vocabulary.match(name))

    def density(item: str) -> float:
        if item in densities:
            return densities[item]
        members = items.members(item)
        return sensor_table.record(members[0] if members else item).density_g_per_ml

    rows = load_rows(args.runs)
    labels = {"nutrition5k": n5k_labels}
    if "omnifood8k" in rows:
        labels["omnifood8k"] = OmniFood8K(DATA / "omnifood8k/0-OminiFood8k").labels()
    summary = {}
    pd.set_option("display.width", 250)
    for dataset, dishes in rows.items():
        variants = [v for v in ORDER if any(v in d["variants"] for d in dishes.values())]
        frame = []
        for dish_id, row in dishes.items():
            label = labels[dataset][dish_id]
            plate = plate_dishes(label, names_of) if dataset == "omnifood8k" else {}
            truth_items: dict[str, float] = defaultdict(float)
            for name, grams in (plate or visible_items(label, items, table)).items():
                truth_items[item_of(name)] += grams
            for variant in variants:
                found = row["variants"].get(variant)
                names = found["names"] if found else []
                volumes = found["volumes"] if found else {}
                mass = sum(v * density(item_of(n)) for n, v in volumes.items())
                score = (
                    naming_score({item_of(n) for n in names}, truth_items) if truth_items else None
                )
                dish_score = naming_score(names, plate) if plate and variant != "free" else None
                frame.append(
                    {
                        "dish_id": dish_id,
                        "variant": variant,
                        "true": label.mass_g,
                        "mass": mass,
                        "failed": not found or not volumes,
                        "n_names": len(names),
                        "main": score.main_named if score else np.nan,
                        "recall": score.mass_recall if score else np.nan,
                        "precision": score.precision if score else np.nan,
                        "dish_main": dish_score.main_named if dish_score else np.nan,
                        "dish_recall": dish_score.mass_recall if dish_score else np.nan,
                        "dish_precision": dish_score.precision if dish_score else np.nan,
                        "single": bool(truth_items)
                        and max(truth_items.values()) >= 0.8 * label.mass_g,
                    }
                )
        frame = pd.DataFrame(frame)
        if dataset == "omnifood8k":
            calibration = set(Path("configs/omnifood8k_calibration.txt").read_text().split())
            frame["split"] = np.where(frame.dish_id.isin(calibration), "calibration", "validation")
            for variant in variants:
                part = frame[(frame.variant == variant) & (frame.split == "calibration")]
                factor = lad_factor(part.mass.to_numpy(), part.true.to_numpy())
                frame.loc[frame.variant == variant, "mass"] *= factor
                print(
                    f"{dataset} {variant}: factor {factor:.3f} from {len(part)} calibration plates"
                )
            frame = frame[frame.split == "validation"]
        table_rows = {}
        for variant in variants:
            part = frame[frame.variant == variant]
            table_rows[variant] = {
                "n": len(part),
                "failed": int(part.failed.sum()),
                **mass_metrics(part.mass.to_numpy(), part.true.to_numpy()),
                "main named": f"{np.nanmean(part.main.astype(float)):.0%}",
                "mass recall": f"{np.nanmean(part.recall):.2f}",
                "precision": f"{np.nanmean(part.precision):.2f}",
                "names per Dish": round(part.n_names.mean(), 1),
            }
            if part.dish_main.notna().any():
                table_rows[variant] |= {
                    "dish main": f"{np.nanmean(part.dish_main.astype(float)):.0%}",
                    "dish recall": f"{np.nanmean(part.dish_recall):.2f}",
                    "dish precision": f"{np.nanmean(part.dish_precision):.2f}",
                }
        result = pd.DataFrame(table_rows).T
        print(f"\n== {dataset}: {frame.dish_id.nunique()} Dishes")
        print(result.to_markdown())
        for group, name in ((True, "single food"), (False, "mixed")):
            sub = frame[frame.single == group]
            if sub.dish_id.nunique() >= 10:
                print(f"\n{dataset}, {name} ({sub.dish_id.nunique()} Dishes)")
                print(
                    pd.DataFrame(
                        {
                            v: mass_metrics(
                                sub[sub.variant == v].mass.to_numpy(),
                                sub[sub.variant == v].true.to_numpy(),
                            )
                            for v in variants
                        }
                    ).T.to_markdown()
                )
        wide = frame.pivot(index="dish_id", columns="variant", values="mass")
        true = frame.groupby("dish_id").true.first()
        errors = {v: (wide[v] - true).abs().to_numpy() for v in variants}
        for a, b in [("menu", "free"), ("tuned", "free"), ("tuned", "menu"), ("truth", "free")]:
            if a in errors and b in errors:
                print(f"MAE {a} minus {b}: {paired_ci(errors[a], errors[b])}")
        summary[dataset] = {"variants": table_rows, "dishes": int(frame.dish_id.nunique())}
        frame.to_csv(args.runs / f"{dataset}.scores.csv", index=False)
    (args.runs / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("SCORE_DONE")


if __name__ == "__main__":
    main()
