"""Score recognizers by the foods they name and by the mass that follows.

The truth is what one could see: a Dish's labeled foods, grouped into Menu Items, without oil,
sauce or seasoning, and without traces too small to segment. OmniFood8K plates are also scored
dish by dish, since every dish on them is weighed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from weighealthy.data.nutrition5k import DishLabel
from weighealthy.estimation.food_table import FoodTable
from weighealthy.recognition.menu import INVISIBLE_GROUPS, MenuItems

MIN_VISIBLE_GRAMS = 10.0
MIN_VISIBLE_SHARE = 0.05


def visible_items(label: DishLabel, items: MenuItems, table: FoodTable) -> dict[str, float]:
    """The Menu Items one could see on a Dish, with their grams, heaviest first."""
    grams: dict[str, float] = defaultdict(float)
    for ingredient in label.ingredients:
        if table.record(ingredient.name).group not in INVISIBLE_GROUPS:
            grams[items.item(ingredient.name)] += ingredient.grams
    kept = {
        item: amount
        for item, amount in grams.items()
        if amount >= MIN_VISIBLE_GRAMS and amount >= MIN_VISIBLE_SHARE * label.mass_g
    }
    return dict(sorted(kept.items(), key=lambda pair: -pair[1]))


def plate_dishes(label: DishLabel, names: Mapping[str, str]) -> dict[str, float]:
    """An OmniFood8K plate's dishes by name, with their grams, heaviest first.

    Empty when the sample lists raw ingredients instead of dishes.
    """
    if not label.ingredients or not all(part.id in names for part in label.ingredients):
        return {}
    grams: dict[str, float] = defaultdict(float)
    for part in label.ingredients:
        grams[names[part.id]] += part.grams
    return dict(sorted(grams.items(), key=lambda pair: -pair[1]))


def nutrition5k_menu(labels: Iterable[DishLabel], items: MenuItems, table: FoodTable) -> list[str]:
    """Every Menu Item seen on at least one of the given Dishes, as a cafeteria's menu."""
    seen = {item for label in labels for item in visible_items(label, items, table)}
    return sorted(seen)


@dataclass(frozen=True)
class NamingScore:
    main_named: bool
    mass_recall: float  # share of the visible grams whose name was given
    precision: float  # share of given names that are there; NaN when nothing was named


def naming_score(named: Iterable[str], truth: Mapping[str, float]) -> NamingScore:
    named = set(named)
    total = sum(truth.values())
    if not truth or total <= 0:
        raise ValueError("A naming score needs at least one visible food.")
    main = max(truth, key=truth.get)
    recall = sum(grams for item, grams in truth.items() if item in named) / total
    precision = len(named & set(truth)) / len(named) if named else math.nan
    return NamingScore(main in named, recall, precision)
