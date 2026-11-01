"""Group Dishes into Scan Chains and hold out whole chains for validation.

Nutrition5k Dishes are scanned incrementally, so consecutive Dishes can show the same Vessel
with one more item added. A random split would place the same Vessel on both sides.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping

from weighealthy.data.nutrition5k import DishLabel

MAX_GAP_SECONDS = 600


def infer_scan_chains(labels: Iterable[DishLabel]) -> list[list[str]]:
    """Link time-adjacent Dishes when the later one adds ingredients and mass to the earlier one."""
    ordered = sorted(labels, key=lambda label: label.timestamp)
    chains: list[list[str]] = []
    previous: DishLabel | None = None
    for label in ordered:
        if previous is not None and _continues(previous, label):
            chains[-1].append(label.dish_id)
        else:
            chains.append([label.dish_id])
        previous = label
    return chains


def validation_split(
    train_ids: Iterable[str],
    labels: Mapping[str, DishLabel],
    fraction: float = 0.1,
    seed: int = 20261101,
) -> tuple[list[str], list[str]]:
    """Return (fit_ids, validation_ids), keeping every Scan Chain on one side."""
    train_ids = list(train_ids)
    chains = infer_scan_chains(labels[dish_id] for dish_id in train_ids)
    random.Random(seed).shuffle(chains)

    target = fraction * len(train_ids)
    validation: list[str] = []
    for chain in chains:
        if len(validation) >= target:
            break
        validation.extend(chain)

    held_out = set(validation)
    return [dish_id for dish_id in train_ids if dish_id not in held_out], validation


def _continues(previous: DishLabel, current: DishLabel) -> bool:
    if current.timestamp - previous.timestamp >= MAX_GAP_SECONDS:
        return False
    previous_ids = {ingredient.id for ingredient in previous.ingredients}
    current_ids = {ingredient.id for ingredient in current.ingredients}
    return previous_ids < current_ids and current.mass_g > previous.mass_g
