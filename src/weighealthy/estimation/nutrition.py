"""Convert Food Volume into mass, calories and macronutrients."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from weighealthy.domain import DishEstimate, FoodEstimate, FoodLabel
from weighealthy.estimation.food_table import FoodTable


def estimate_dish(
    dish_id: str,
    labels: Iterable[FoodLabel],
    volumes_ml: Mapping[str, float],
    table: FoodTable,
) -> DishEstimate:
    """Build the Dish Estimate from each Food Item's volume and Food Table record."""
    foods = []
    for label in labels:
        volume = volumes_ml.get(label.name, 0.0)
        if volume <= 0:
            continue
        record = table.record(label.vocabulary_entry)
        amounts = record.amounts(volume * record.density_g_per_ml)
        foods.append(FoodEstimate(label=label, volume_ml=volume, **amounts))
    return DishEstimate(dish_id=dish_id, foods=tuple(foods))
