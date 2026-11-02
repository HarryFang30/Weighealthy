"""The interface every recognizer implements, and the JSON answer format they share."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from weighealthy.domain import DishError, View, ViewKind

FOOD_LIST_PROMPT = """\
These photos show one dish from different angles.
List every distinct kind of food you can see, one entry per kind, such as "tomato", "lettuce" or \
"chicken". Use a short English noun phrase for each. Do not list plates, utensils, seasonings or \
anything you cannot see.
Answer only with JSON in this form: {"foods": ["tomato", "lettuce"]}"""


class RecognitionError(DishError):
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
    cleaned = (name.strip().lower() for name in names)
    return list(dict.fromkeys(name for name in cleaned if name))
