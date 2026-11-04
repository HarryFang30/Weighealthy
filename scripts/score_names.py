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

DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "/workspace/datasets"))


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
    results = {}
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
            rows.append(row)
        frame = pd.DataFrame(rows).astype(float)
        results[variant] = {"plates": len(frame)} | {
            key: round(float(np.nanmean(frame[key])), 3) for key in frame.columns
        }
    order = [v for v in ("free", "menu", "tuned") if v in results] + [
        v for v in results if v not in ("free", "menu", "tuned")
    ]
    print(pd.DataFrame(results).T.loc[order].to_markdown())
    (args.names / f"summary_{args.split}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
