"""Food names that a person gives instead of the vision-language model, such as in a demo.

A wrong name gives a food the wrong density, a main cause of the largest mass errors.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from weighealthy.domain import View
from weighealthy.recognition.base import RecognitionError


class GivenFoods:
    """A Recognizer that answers with the names it was given, cleaned like a model's answer."""

    def __init__(self, names: Iterable[str]) -> None:
        cleaned = (name.strip().lower() for name in names)
        self.names = list(dict.fromkeys(name for name in cleaned if name))
        if not self.names:
            raise ValueError("Give at least one food name.")

    def recognize(self, views: Sequence[View]) -> list[str]:
        return list(self.names)

    @property
    def cache_key(self) -> str:
        """What the stage cache keys these names by, apart from any recognizer's answers."""
        return json.dumps({"given": self.names})


class UnnamedFoods:
    """Stands in for a recognizer that was not loaded: every Dish's foods must be named."""

    def recognize(self, views: Sequence[View]) -> list[str]:
        raise RecognitionError("Name the foods: this pipeline loaded no recognizer.")
