"""The interfaces of the two questions put to the vision-language model, and their answer formats.

A Recognizer names the visible foods. A DirectEstimator asks for the Dish totals outright.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Protocol

from weighealthy.domain import DirectEstimate, DishError, View, ViewKind

FOOD_LIST_PROMPT = """\
These photos show one dish from different angles.
List every distinct kind of food you can see, one entry per kind, such as "tomato", "lettuce" or \
"chicken". Use a short English noun phrase for each. Do not list plates, utensils, seasonings or \
anything you cannot see.
Answer only with JSON in this form: {"foods": ["tomato", "lettuce"]}"""
# The hand-run chat baselines use this prompt too, so every Direct Estimate answers one question.
DIRECT_ESTIMATE_PROMPT = """\
These photos show one dish of food. Estimate the total mass in grams and the total energy in \
kilocalories of all the food on the dish, including anything mixed in or under other food.
Answer only with JSON in this form: {"mass_g": 250, "energy_kcal": 400}"""


class RecognitionError(DishError):
    """The model's answer could not be read in the requested form."""


class Recognizer(Protocol):
    def recognize(self, views: Sequence[View]) -> list[str]:
        """Return the names of the visible foods across the given Views of one Dish."""
        ...


class DirectEstimator(Protocol):
    def estimate_totals(self, views: Sequence[View]) -> DirectEstimate:
        """Return the totals the model states for one Dish from the given Views."""
        ...


def select_views(views: Sequence[View], limit: int) -> list[View]:
    """Pick up to limit Views, the Top-down View first and the others evenly spaced."""
    top = [view for view in views if view.kind is ViewKind.TOP_DOWN]
    others = [view for view in views if view.kind is not ViewKind.TOP_DOWN]
    remaining = limit - len(top)
    if remaining <= 0:
        return top[:limit]
    step = max(1, len(others) / remaining)
    return top + [others[int(i * step)] for i in range(min(remaining, len(others)))]


def parse_food_list(answer: str) -> list[str]:
    """Extract unique, lowercase food names from a model answer.

    Reads the list itself, because answers sometimes lose the closing brace or run out of tokens.
    Some answers ignore the requested form and use a Markdown list instead.
    """
    match = re.search(r'"foods"\s*:\s*\[(.*?)(\]|$)', answer, flags=re.DOTALL)
    if match is None:
        names = re.findall(r"^\s*[-*]\s+\**(.+?)\**\s*$", answer, flags=re.MULTILINE)
        if not names:
            raise RecognitionError(f"No food list in answer: {answer!r}")
    else:
        names = re.findall(r'"([^"]*)"', match.group(1))
        if not match.group(2) and not names:
            raise RecognitionError(f"Malformed food list: {answer!r}")
    return clean_names(names)


def clean_names(names: Iterable[str]) -> list[str]:
    """Lowercase the names and drop empty and repeated ones, keeping their order."""
    cleaned = (name.strip().lower() for name in names)
    return list(dict.fromkeys(name for name in cleaned if name))


def parse_totals(answer: str) -> DirectEstimate:
    """Read mass and energy from the last JSON object in a model answer."""
    objects = re.findall(r"\{[^{}]*\}", answer)
    if not objects:
        raise RecognitionError(f"No JSON object in answer: {answer!r}")
    try:
        totals = json.loads(objects[-1])
        return DirectEstimate(float(totals["mass_g"]), float(totals["energy_kcal"]))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise RecognitionError(f"Malformed totals: {answer!r}") from error
