"""Examples that teach a vision-language model to name a plate's foods from a Menu.

Each example pairs two Views of a plate with a Menu that holds the true items among random others,
so the model learns to choose from whatever Menu it is given instead of memorizing one. The answer
lists the true items heaviest first, in the JSON form the Menu prompt asks for.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass

from weighealthy.recognition.menu import menu_prompt

MIN_MENU = 20
EXTRA_ITEMS = 5


@dataclass(frozen=True)
class MenuExample:
    """One plate: its Views (Top-down first), the true Menu Items, and the full Menu they come from."""

    dish_id: str
    top_views: tuple[str, ...]
    other_views: tuple[str, ...]
    truth: tuple[str, ...]
    menu: tuple[str, ...]


def sample_menu(truth: Sequence[str], menu: Sequence[str], rng: random.Random) -> list[str]:
    """The true items and a random number of others from the full Menu, shuffled."""
    others = [item for item in menu if item not in set(truth)]
    smallest = min(len(menu), max(len(truth) + EXTRA_ITEMS, MIN_MENU))
    size = rng.randint(smallest, max(smallest, len(menu)))
    chosen = list(truth) + rng.sample(others, max(0, min(len(others), size - len(truth))))
    rng.shuffle(chosen)
    return chosen


def sample_views(example: MenuExample, count: int, rng: random.Random) -> list[str]:
    """A Top-down View first, then others; half the time the Views the recognizer would pick."""
    if rng.random() < 0.5:
        picked = list(example.top_views[:count])
        rest = list(example.other_views)
        step = max(1, len(rest) / max(1, count - len(picked)))
        picked += [rest[int(i * step)] for i in range(min(count - len(picked), len(rest)))]
        return picked
    first = rng.choice(example.top_views)
    pool = [v for v in (*example.top_views, *example.other_views) if v != first]
    return [first, *rng.sample(pool, min(count - 1, len(pool)))]


def render(example: MenuExample, rng: random.Random, views: int = 2) -> tuple[list[str], str, str]:
    """Image paths, prompt and answer for one pass over an example."""
    prompt = menu_prompt(sample_menu(example.truth, example.menu, rng))
    answer = json.dumps({"foods": list(example.truth)})
    return sample_views(example, views, rng), prompt, answer
