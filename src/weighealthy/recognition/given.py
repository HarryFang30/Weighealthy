"""Food names that a person gives instead of the vision-language model, such as in a demo.

A wrong name gives a food the wrong density, a main cause of the largest mass errors.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from weighealthy.domain import View


class GivenFoods:
    """A Recognizer that answers with the names it was given, cleaned like a model's answer."""

    def __init__(self, names: Iterable[str]) -> None:
        cleaned = (name.strip().lower() for name in names)
        self.names = list(dict.fromkeys(name for name in cleaned if name))
        if not self.names:
            raise ValueError("Give at least one food name.")

    def recognize(self, views: Sequence[View]) -> list[str]:
        return list(self.names)
