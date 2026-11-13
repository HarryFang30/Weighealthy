"""Score recognition alone on OmniFood8K plates named by name_plates.py.

Dish level compares menu answers with the weighed dishes. Food level maps every name, free or
from the menu, to its Menu Item as score_recognizers.py does, so free naming can be compared too.

    python scripts/score_names.py --names runs/recognition/names --split test
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from weighealthy.data.omnifood8k import OmniFood8K, dish_entries, dish_names
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.recognition import naming_score, plate_dishes
from weighealthy.recognition.menu import MenuItems
from weighealthy.recognition.vocabulary import Vocabulary

# The datasets; see scripts/README.md.
DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "data"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    table = FoodTable.load()
    items = MenuItems.load(table.names)
    vocabulary = Vocabulary(table.names)
    names_of = dish_names()
    entry_of_dish = {names_of[i]: entry for i, entry in dish_entries().items()}
    item_set = set(items.items)

    def item_of(name: str) -> str:
        if name in entry_of_dish:
            return items.item(entry_of_dish[name])
        return name if name in item_set else items.item(vocabulary.match(name))

    labels = OmniFood8K(DATA / "omnifood8k/0-OminiFood8k").labels()
    answers: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for path in sorted(args.names.glob(f"omnifood8k_{args.split}.*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            answers[row["variant"]][row["dish_id"]] = row["names"]
    results, frames = {}, {}
    for variant, named in answers.items():
        rows = []
        for dish_id, names in named.items():
            plate = plate_dishes(labels[dish_id], names_of)
            if not plate:
                continue
            foods: dict[str, float] = defaultdict(float)
            for dish, grams in plate.items():
                foods[item_of(dish)] += grams
            food = naming_score({item_of(n) for n in names}, foods)
            row = {"main": food.main_named, "recall": food.mass_recall, "precision": food.precision}
            if variant != "free":
                dish = naming_score(names, plate)
                row |= {
                    "dish main": dish.main_named,
                    "dish recall": dish.mass_recall,
                    "dish precision": dish.precision,
                    "plate exact": set(names) == set(plate),
                }
            rows.append({"dish_id": dish_id, **row})
        frame = pd.DataFrame(rows).set_index("dish_id").astype(float)
        frames[variant] = frame
        results[variant] = {"plates": len(frame)} | {
            key: round(float(np.nanmean(frame[key])), 3) for key in frame.columns
        }
    order = [v for v in ("free", "menu", "tuned") if v in results] + [
        v for v in results if v not in ("free", "menu", "tuned")
    ]
    print(pd.DataFrame(results).T.loc[order].to_markdown())
    rng = np.random.default_rng(0)
    for a, b in (("tuned", "menu"), ("menu", "free"), ("tuned", "free")):
        if a not in frames or b not in frames:
            continue
        for key in ("main", "dish main"):
            if key not in frames[a] or key not in frames[b]:
                continue
            both = frames[a][[key]].join(frames[b][[key]], rsuffix="_b").dropna()
            diff = (both[key] - both[f"{key}_b"]).to_numpy()
            draws = diff[rng.integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            print(f"{key}, {a} minus {b}: {diff.mean():+.3f} (95% CI {low:+.3f} to {high:+.3f})")
    (args.names / f"summary_{args.split}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
