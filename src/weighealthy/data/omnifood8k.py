"""Read OmniFood8K (Yu et al., CVPR 2026): one plate per sample, seen by six cameras about 50 cm
above the table, with every dish on the plate weighed.

Layout of the unpacked archive:

    0-OminiFood8k/8036/<id>/camera_0.jpg ... camera_5.jpg
    0-OminiFood8k/8k-result.xlsx         totals and each dish's weight, energy in kJ
    0-OminiFood8k/train_new333.txt       the official split, one sample per line, ID first
    0-OminiFood8k/test_new333.txt

Samples become Dishes named omnifood8k_<id>. Each weighed dish becomes an Ingredient named after the
Vocabulary entry of its main food, from resources/omnifood8k_dishes.csv, so Food Items can be scored
per dish. A sample that is a single dish lists its raw ingredients instead, which go through the
Vocabulary.
"""

from __future__ import annotations

import csv
from importlib import resources
from pathlib import Path

from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.domain import Dish, View, ViewKind

KJ_PER_KCAL = 4.184
CAMERAS = 6
# Within 5 degrees of vertical in VGGT-Omega's poses; the other four lean 6 to 24 degrees.
TOP_DOWN_CAMERAS = (3, 4)
PREFIX = "omnifood8k_"
SPLIT_FILES = {"train": "train_new333.txt", "test": "test_new333.txt"}
LABEL_FILE = "8k-result.xlsx"
# Each row holds the sample totals, then six columns per component starting at the seventh.
FIRST_COMPONENT = 6
COMPONENT_FIELDS = 6


class OmniFood8K:
    def __init__(self, root: Path) -> None:
        """root is the folder that holds 8036/ and the label files."""
        self.root = Path(root)

    def split(self, name: str) -> list[str]:
        text = (self.root / SPLIT_FILES[name]).read_text()
        return [PREFIX + line.split()[0] for line in text.splitlines() if line.strip()]

    def dish(self, dish_id: str) -> Dish:
        folder = self.root / "8036" / dish_id.removeprefix(PREFIX)
        views = tuple(
            View(
                f"camera_{i}",
                folder / f"camera_{i}.jpg",
                ViewKind.TOP_DOWN if i in TOP_DOWN_CAMERAS else ViewKind.SIDE,
            )
            for i in range(CAMERAS)
        )
        return Dish(dish_id, views)

    def labels(self) -> dict[str, DishLabel]:
        """Totals come from the split files, which the authors score against.

        Each sample's weighed dishes come from the label table.
        """
        components = self._components()
        labels = {}
        for name in SPLIT_FILES:
            for line in (self.root / SPLIT_FILES[name]).read_text().splitlines():
                if not line.strip():
                    continue
                sample, mass, kilojoules, protein, fat, carb = line.split()
                dish_id = PREFIX + sample
                labels[dish_id] = DishLabel(
                    dish_id=dish_id,
                    energy_kcal=float(kilojoules) / KJ_PER_KCAL,
                    mass_g=float(mass),
                    fat_g=float(fat),
                    carb_g=float(carb),
                    protein_g=float(protein),
                    ingredients=components.get(dish_id, ()),
                )
        return labels

    def _components(self) -> dict[str, tuple[IngredientLabel, ...]]:
        import openpyxl

        from weighealthy.estimation.food_table import FoodTable
        from weighealthy.recognition.vocabulary import Vocabulary

        dishes = dish_entries()
        vocabulary = Vocabulary(FoodTable.load().names)
        book = openpyxl.load_workbook(self.root / LABEL_FILE, read_only=True, data_only=True)
        components = {}
        for row in book.worksheets[0].iter_rows(min_row=2, values_only=True):
            if not isinstance(row[0], int):
                continue
            parts = []
            for k in range(FIRST_COMPONENT, len(row) - 2, COMPONENT_FIELDS):
                component, grams, kilojoules = row[k], row[k + 1], row[k + 2]
                if component in (None, "") or not isinstance(grams, int | float):
                    continue
                name = dishes.get(str(component)) or vocabulary.match(str(component))
                energy = kilojoules / KJ_PER_KCAL if isinstance(kilojoules, int | float) else 0.0
                parts.append(IngredientLabel(str(component), name, float(grams), energy))
            components[PREFIX + str(row[0])] = tuple(parts)
        return components


def dish_entries() -> dict[str, str]:
    """Map each OmniFood8K dish ID to the Vocabulary entry of its main food."""
    return {row["name_id"]: row["vocabulary_entry"] for row in _dish_rows()}


def dish_names() -> dict[str, str]:
    """Map each OmniFood8K dish ID to its English name, lowercased, such as "mapo tofu"."""
    return {row["name_id"]: row["name_en"].strip().lower() for row in _dish_rows()}


def _dish_rows() -> list[dict[str, str]]:
    package = resources.files("weighealthy.resources")
    with (package / "omnifood8k_dishes.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))
