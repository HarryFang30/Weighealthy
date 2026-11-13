"""Baseline: ask the vision-language model for the Dish totals directly, with no geometry."""

from __future__ import annotations

from weighealthy.domain import UNKNOWN, Dish, DishEstimate, FoodEstimate, FoodLabel
from weighealthy.recognition.base import DirectEstimator

WHOLE_DISH = FoodLabel("whole dish", UNKNOWN)


class VlmDirectEstimator:
    """Score the Direct Estimate on its own, like any other run."""

    def __init__(self, direct: DirectEstimator) -> None:
        self._direct = direct

    def estimate(self, dish: Dish) -> DishEstimate:
        totals = self._direct.estimate_totals(dish.views)
        food = FoodEstimate(WHOLE_DISH, 0.0, totals.mass_g, totals.energy_kcal, 0.0, 0.0, 0.0)
        return DishEstimate(dish.id, (food,))
