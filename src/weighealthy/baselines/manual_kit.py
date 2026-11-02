"""A kit for running baselines by hand in chat products such as Claude and ChatGPT.

`export_kit` writes a fixed sample of Dishes, one prompt and a results sheet to fill in.
`load_results` reads the sheet back so it can be scored like any other run.
"""

from __future__ import annotations

import csv
import random
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from weighealthy.data.nutrition5k import DishLabel
from weighealthy.domain import Dish, ViewKind

DIRECT_ESTIMATE_PROMPT = """\
These photos show one dish of food. Estimate the total mass in grams and the total energy in \
kilocalories of all the food on the dish, including anything mixed in or under other food.
Answer only with JSON in this form: {"mass_g": 250, "energy_kcal": 400}"""
RESULT_COLUMNS = ["dish_id", "service", "mode", "mass_g", "energy_kcal", "model", "date"]
ENERGY_STRATA = 4


def sample_dishes(
    dish_ids: Sequence[str], labels: Mapping[str, DishLabel], count: int, seed: int = 20261101
) -> list[str]:
    """Draw Dishes evenly from each energy quartile, so the sample spans small and large meals."""
    ordered = sorted(dish_ids, key=lambda dish_id: labels[dish_id].energy_kcal)
    rng = random.Random(seed)
    sampled: list[str] = []
    for index, stratum in enumerate(np.array_split(ordered, ENERGY_STRATA)):
        size = count // ENERGY_STRATA + (index < count % ENERGY_STRATA)
        sampled.extend(rng.sample(list(stratum), size))
    return sorted(sampled)


def export_kit(
    dishes: Iterable[Dish],
    output_dir: Path,
    services: Sequence[str] = ("claude", "chatgpt"),
    modes: Sequence[str] = ("single", "multi"),
) -> None:
    """Write images per Dish, the shared prompt and a results sheet with one row per chat."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompt.txt").write_text(DIRECT_ESTIMATE_PROMPT + "\n")

    dish_ids = []
    for dish in dishes:
        dish_ids.append(dish.id)
        dish_dir = output_dir / "dishes" / dish.id
        (dish_dir / "multi").mkdir(parents=True, exist_ok=True)
        for view in dish.views:
            shutil.copy(view.path, dish_dir / "multi" / view.path.name)
            if view.kind is ViewKind.TOP_DOWN:
                shutil.copy(view.path, dish_dir / f"single{view.path.suffix}")

    with open(output_dir / "results.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RESULT_COLUMNS)
        for dish_id in dish_ids:
            for service in services:
                for mode in modes:
                    writer.writerow([dish_id, service, mode, "", "", "", ""])


def load_results(path: Path) -> dict[str, pd.DataFrame]:
    """Read a filled-in sheet into one frame per service and mode, skipping empty rows."""
    results = pd.read_csv(path).dropna(subset=["mass_g", "energy_kcal"])
    return {
        f"{service}_{mode}": group.set_index("dish_id")[["mass_g", "energy_kcal"]]
        for (service, mode), group in results.groupby(["service", "mode"])
    }
