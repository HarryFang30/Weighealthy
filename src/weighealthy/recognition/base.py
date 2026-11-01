"""The interface every recognizer implements, and the JSON answer format they share."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol

from weighealthy.domain import View, ViewKind

FOOD_LIST_PROMPT = """\
These photos show one dish from different angles.
List every distinct kind of food you can see, one entry per kind, such as "tomato", "lettuce" or \
"chicken". Use a short English noun phrase for each. Do not list plates, utensils, seasonings or \
anything you cannot see.
Answer only with JSON in this form: {"foods": ["tomato", "lettuce"]}"""


class RecognitionError(ValueError):
    """The model's answer could not be read as a food list."""


class Recognizer(Protocol):
    def recognize(self, views: Sequence[View]) -> list[str]:
        """Return the names of the visible foods across the given Views of one Dish."""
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
    """Extract unique, lowercase food names from a model answer."""
    match = re.search(r"\{.*\}", answer, flags=re.DOTALL)
    if match is None:
        raise RecognitionError(f"No JSON object in answer: {answer!r}")
    try:
        foods = json.loads(match.group())["foods"]
    except (json.JSONDecodeError, KeyError) as error:
        raise RecognitionError(f"Malformed food list: {answer!r}") from error
    names = [str(food).strip().lower() for food in foods]
    return list(dict.fromkeys(name for name in names if name))
