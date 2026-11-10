"""Turn the Food_Calibration_Test download into capture folders with labels.

    python scripts/prepare_food_calibration_test.py DOWNLOAD CAPTURES

The dataset (https://huggingface.co/datasets/HenryZ07/Food_Calibration_Test) holds five phone
photos of each Dish with an MCard beside it, the first taken from above, and Label.txt with each
food's grams. Each Dish becomes CAPTURES/<dish_id>/top.jpg and views/*.jpg with a long side of
2048 px. labels.csv holds the Dish totals as `weighealthy evaluate --captures` reads them, and
foods.csv one row per food: dish_id, set, food, grams and the names capture_trial.py gives the
pipeline for it, separated by semicolons.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from PIL import Image

LONG_SIDE_PX = 2048
SETS = {"Calibration": "cal", "Test": "test"}
# English names that SAM 3 can find and the Vocabulary can match, where the label's own would not.
NAMES = {
    "assorted_cookies": ["cookies"],
    "cocacola": ["cola"],
    "cucumber_slices": ["cucumber"],
    "cantaloupe_and_honeydew": ["cantaloupe", "honeydew melon"],
    "fries": ["french fries"],
    "thick_cut_fries": ["french fries"],
    "cherry_tomato": ["cherry tomatoes"],
    "melon": ["cantaloupe"],
    "fried_chicken_wings": ["chicken wings"],
}


def read_labels(path: Path) -> dict[tuple[str, int], list[tuple[str, float]]]:
    """Return each Dish's (food, grams) rows, keyed by its section and number in Label.txt."""
    foods: dict[tuple[str, int], list[tuple[str, float]]] = {}
    section = ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if header := re.fullmatch(r"\[(\w+)\]", line):
            section = header.group(1)
            continue
        number, food, grams = line.split()
        foods.setdefault((section, int(number)), []).append((food, float(grams)))
    return foods


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("download", type=Path)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()

    labels = read_labels(args.download / "Label.txt")
    totals, food_rows = [], []
    for section, prefix in SETS.items():
        folders = [path for path in (args.download / section).iterdir() if path.is_dir()]
        for folder in sorted(folders, key=lambda path: int(path.name.split("_")[0])):
            number, name = folder.name.split("_", 1)
            dish_id = f"{prefix}_{int(number):02d}_{name}"
            photos = sorted(folder.glob("*.png"))
            (args.captures / dish_id / "views").mkdir(parents=True, exist_ok=True)
            for index, photo in enumerate(photos):
                image = Image.open(photo).convert("RGB")
                image.thumbnail((LONG_SIDE_PX, LONG_SIDE_PX), Image.LANCZOS)
                target = "top.jpg" if index == 0 else f"views/{photo.stem[-2:]}.jpg"
                image.save(args.captures / dish_id / target, quality=92)
            foods = labels[(section, int(number))]
            totals.append((dish_id, round(sum(grams for _, grams in foods), 1), ""))
            for food, grams in foods:
                names = NAMES.get(food, [food.replace("_", " ")])
                food_rows.append((dish_id, section.lower(), food, grams, ";".join(names)))
            print(dish_id, len(photos), "photos", foods, flush=True)

    with open(args.captures / "labels.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dish_id", "mass_g", "energy_kcal"])
        writer.writerows(totals)
    with open(args.captures / "foods.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dish_id", "set", "food", "grams", "names"])
        writer.writerows(food_rows)
    print(f"{len(totals)} Dishes, {len(food_rows)} foods")


if __name__ == "__main__":
    main()
