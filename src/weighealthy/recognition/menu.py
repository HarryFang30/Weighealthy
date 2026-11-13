"""Recognition by choosing from a Menu, so that every name the model gives has a density.

Free naming leaves a fuzzy match to pick among near-identical Vocabulary entries, each with its own
fitted density, and Chinese dishes have no entry at all. A Menu lists Menu Items instead:
Vocabulary entries that are one food in one form share an item (resources/menu_items.yaml), any
other entry is an item alone, and a dish such as an OmniFood8K one is an item measured with its
main food's density.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Protocol

import yaml
from rapidfuzz import fuzz, process

from weighealthy.domain import UNKNOWN, View
from weighealthy.recognition.base import parse_food_list, select_views

MENU_PROMPT = """\
These photos show one dish from different angles.
Which foods on this menu can you see? Menu: {menu}.
Name each food you see once, exactly as the menu writes it, and leave out anything that is not \
on the menu.
Answer only with JSON in this form: {{"foods": ["menu name", "menu name"]}}"""
# An answer at least this close to a Menu Item names that item; anything further is dropped.
MENU_MATCH_SCORE = 85
# Food groups no one sees as a food of its own on a plate.
INVISIBLE_GROUPS = frozenset({"oils_fats", "sauces", "seasonings", "beverages", UNKNOWN})


class Chat(Protocol):
    def ask(self, image_paths: Sequence, prompt: str, max_new_tokens: int = 256) -> str: ...


def menu_prompt(menu: Sequence[str]) -> str:
    return MENU_PROMPT.format(menu="; ".join(menu))


def match_menu(names: Iterable[str], menu: Sequence[str]) -> list[str]:
    """Map answers to Menu Items in order, dropping repeats and answers that match no item."""
    lookup = {item.lower(): item for item in menu}
    matched: list[str] = []
    for name in names:
        key = name.strip().lower()
        item = lookup.get(key)
        if item is None:
            best = process.extractOne(
                key, list(lookup), scorer=fuzz.ratio, score_cutoff=MENU_MATCH_SCORE
            )
            item = lookup[best[0]] if best is not None else None
        if item is not None and item not in matched:
            matched.append(item)
    return matched


class MenuRecognizer:
    """A Recognizer that asks a vision-language model which items of a fixed Menu it sees."""

    def __init__(self, chat: Chat, menu: Sequence[str], max_views: int = 2) -> None:
        if not menu:
            raise ValueError("A Menu needs at least one item.")
        self.menu = list(dict.fromkeys(menu))
        self._chat = chat
        self._max_views = max_views
        self._prompt = menu_prompt(self.menu)

    def recognize(self, views: Sequence[View]) -> list[str]:
        selected = select_views(views, self._max_views)
        answer = self._chat.ask([view.path for view in selected], self._prompt)
        return match_menu(parse_food_list(answer), self.menu)


@dataclass(frozen=True)
class MenuItems:
    """The Menu Item that each Vocabulary entry belongs to."""

    item_of: Mapping[str, str]

    @classmethod
    def load(cls, entries: Iterable[str]) -> MenuItems:
        package = resources.files("weighealthy.resources")
        merged = yaml.safe_load((package / "menu_items.yaml").read_text())
        item_of = {entry: entry for entry in entries}
        for item, members in merged.items():
            for member in members:
                if member not in item_of:
                    raise ValueError(f"{member!r} in menu_items.yaml is not a Vocabulary entry.")
                item_of[member] = item
        return cls(item_of)

    @property
    def items(self) -> list[str]:
        return list(dict.fromkeys(self.item_of.values()))

    def item(self, entry: str) -> str:
        """The item of a Vocabulary entry; a name outside the Vocabulary is an item alone."""
        return self.item_of.get(entry, entry)

    def members(self, item: str) -> list[str]:
        return [entry for entry, owner in self.item_of.items() if owner == item]
