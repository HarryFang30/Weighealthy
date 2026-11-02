"""Baseline: ask the vision-language model for the Dish totals directly, with no geometry."""

from __future__ import annotations

import json
import re

from weighealthy.baselines.manual_kit import DIRECT_ESTIMATE_PROMPT
from weighealthy.domain import Dish, DishEstimate, FoodEstimate, FoodLabel
from weighealthy.recognition.base import RecognitionError, select_views

WHOLE_DISH = FoodLabel("whole dish", "unknown")
# Models often reason before they answer, and a cut-off answer has no totals to read.
MAX_ANSWER_TOKENS = 1024


class VlmDirectEstimator:
    def __init__(self, model: str, device: str, max_views: int = 4) -> None:
        from weighealthy.recognition.qwen import QwenChat

        self._chat = QwenChat(model, device, MAX_ANSWER_TOKENS)
        self._max_views = max_views

    def estimate(self, dish: Dish) -> DishEstimate:
        views = select_views(dish.views, self._max_views)
        answer = self._chat.ask([view.path for view in views], DIRECT_ESTIMATE_PROMPT)
        mass, energy = parse_totals(answer)
        food = FoodEstimate(WHOLE_DISH, 0.0, mass, energy, 0.0, 0.0, 0.0)
        return DishEstimate(dish.id, (food,))


def parse_totals(answer: str) -> tuple[float, float]:
    """Read mass and energy from the last JSON object in a model answer."""
    objects = re.findall(r"\{[^{}]*\}", answer)
    if not objects:
        raise RecognitionError(f"No JSON object in answer: {answer!r}")
    try:
        totals = json.loads(objects[-1])
        return float(totals["mass_g"]), float(totals["energy_kcal"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise RecognitionError(f"Malformed totals: {answer!r}") from error
