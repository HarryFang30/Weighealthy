"""Fit a density for each food of a capture setup from Dishes whose foods were weighed apart.

The Food Table's densities come from Nutrition5k. A setup that serves other foods, or the same
foods cooked and plated differently, can measure its own Effective Density: a weighed food's
grams divided by the Food Volume the pipeline measured for it. A food's density is the median
over the Dishes it was weighed on, and it holds for the configuration and the way of serving it
was measured with.

A serving whose density falls outside the range a food can have is not used: most of it was
hidden from every View, or its Food Mask lay elsewhere.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from weighealthy.data.captures import WeighedFood
from weighealthy.domain import DishEstimate
from weighealthy.estimation.food_table import UNKNOWN, FoodTable
from weighealthy.experiments.calibration import DENSITY_RANGE, MIN_VOLUME_ML

# Meat, the densest of common foods, is about 1.1 g/ml. A fitted density well above that says
# the pipeline measured less Food Volume than the food has.
DENSE = 1.2


@dataclass(frozen=True)
class WeighedServing:
    """A weighed food on one Dish, with the Food Volume measured under each of its entries."""

    dish_id: str
    food: str
    grams: float
    volumes_ml: Mapping[str, float]

    @property
    def volume_ml(self) -> float:
        return sum(self.volumes_ml.values())

    @property
    def density(self) -> float | None:
        """Grams per millilitre of measured Food Volume, or None when none was measured."""
        return self.grams / self.volume_ml if self.volume_ml >= MIN_VOLUME_ML else None


@dataclass(frozen=True)
class DensityFit:
    densities: dict[str, float]
    # The servings behind each entry's density, and those left out with the reason.
    used: dict[str, list[WeighedServing]]
    unused: list[tuple[WeighedServing, str]]


def measure_servings(
    dish_id: str, weighed: Sequence[WeighedFood], estimate: DishEstimate
) -> list[WeighedServing]:
    """Pair each weighed food of a Dish with the Food Volume measured under its names."""
    measured = {item.label.name: item for item in estimate.foods}
    servings = []
    for food in weighed:
        volumes: dict[str, float] = defaultdict(float)
        for name in food.names:
            if name in measured:
                volumes[measured[name].label.vocabulary_entry] += measured[name].volume_ml
        servings.append(WeighedServing(dish_id, food.food, food.grams, dict(volumes)))
    return servings


def fit_serving_densities(servings: Iterable[WeighedServing]) -> DensityFit:
    """Fit each Vocabulary entry's density as the median over the servings measured under it."""
    low, high = DENSITY_RANGE
    used: dict[str, list[WeighedServing]] = defaultdict(list)
    unused = []
    for serving in servings:
        density = serving.density
        if density is None:
            unused.append((serving, "no Food Volume was measured for it"))
        elif UNKNOWN in serving.volumes_ml:
            unused.append((serving, "its name matches no Vocabulary entry"))
        elif not low <= density <= high:
            reason = f"{density:.2f} g/ml is outside {low} to {high}: hidden from the Views?"
            unused.append((serving, reason))
        else:
            for entry in serving.volumes_ml:
                used[entry].append(serving)
    densities = {
        entry: float(median(serving.density for serving in measured))
        for entry, measured in used.items()
    }
    return DensityFit(densities, dict(used), unused)


def dish_masses(
    servings: Iterable[WeighedServing], densities: Mapping[str, float], table: FoodTable
) -> dict[str, float]:
    """Each Dish's mass with these densities, an entry without one taking the table's."""
    masses: dict[str, float] = defaultdict(float)
    for serving in servings:
        masses[serving.dish_id] += sum(
            volume * densities.get(entry, table.record(entry).density_g_per_ml)
            for entry, volume in serving.volumes_ml.items()
        )
    return dict(masses)


def left_out_masses(servings: Sequence[WeighedServing], table: FoodTable) -> dict[str, float]:
    """Each Dish's mass with densities fitted on the Dishes that share none of its food.

    This is what the fitted densities would give on a Dish they have not seen. Dishes that hold
    the same serving, a food of the same weight photographed again, are left out together.
    """
    group_of = _shared_servings(servings)
    masses = {}
    for group in set(group_of.values()):
        inside = [serving for serving in servings if group_of[serving.dish_id] == group]
        outside = [serving for serving in servings if group_of[serving.dish_id] != group]
        masses.update(dish_masses(inside, fit_serving_densities(outside).densities, table))
    return masses


def _shared_servings(servings: Iterable[WeighedServing]) -> dict[str, str]:
    """Group the Dishes that a serving links: each Dish maps to one Dish of its group."""
    group_of: dict[str, str] = {}

    def find(dish_id: str) -> str:
        while group_of.setdefault(dish_id, dish_id) != dish_id:
            dish_id = group_of[dish_id]
        return dish_id

    first_dish: dict[tuple[str, float], str] = {}
    for serving in servings:
        seen_on = first_dish.setdefault((serving.food, serving.grams), serving.dish_id)
        group_of[find(serving.dish_id)] = find(seen_on)
    return {dish_id: find(dish_id) for dish_id in group_of}


def save_fit(fit: DensityFit, path: Path) -> None:
    """Write the densities for `--densities` to read, with the servings behind each."""

    def row(serving: WeighedServing) -> dict:
        return {
            "dish_id": serving.dish_id,
            "food": serving.food,
            "grams": serving.grams,
            "volume_ml": round(serving.volume_ml, 1),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "densities": {entry: round(fit.densities[entry], 4) for entry in sorted(fit.used)},
                "servings": {
                    entry: [row(s) for s in fit.used[entry]] for entry in sorted(fit.used)
                },
                "unused": [{**row(serving), "reason": reason} for serving, reason in fit.unused],
            },
            indent=2,
        )
    )


def describe_fit(servings: Sequence[WeighedServing], fit: DensityFit, table: FoodTable) -> str:
    """Each fitted density beside the table's, and each Dish's mass with either."""
    lines = [
        f"{'Vocabulary entry':24} {'Dishes':>6} {'servings':>8} {'table':>6} {'fitted':>6}  g/ml"
    ]
    for entry in sorted(fit.densities):
        used = fit.used[entry]
        distinct = len({(serving.food, serving.grams) for serving in used})
        lines.append(
            f"{entry:24} {len(used):6d} {distinct:8d} "
            f"{table.record(entry).density_g_per_ml:6.2f} {fit.densities[entry]:6.2f}"
        )
    lines += [f"Not used: {s.food} on {s.dish_id}: {reason}" for s, reason in fit.unused]
    if dense := sorted(entry for entry, density in fit.densities.items() if density > DENSE):
        lines.append(
            f"Denser than {DENSE:g} g/ml, which few foods are, so part of each was probably "
            f"out of sight: {', '.join(dense)}"
        )

    weighed: dict[str, float] = defaultdict(float)
    for serving in servings:
        weighed[serving.dish_id] += serving.grams
    masses = {
        "table": dish_masses(servings, {}, table),
        "fitted": dish_masses(servings, fit.densities, table),
        "left out": left_out_masses(servings, table),
    }
    lines.append(f"\n{'Dish':40} {'weighed':>8} " + " ".join(f"{name:>8}" for name in masses))
    for dish_id, grams in weighed.items():
        row = " ".join(f"{by_dish[dish_id]:8.0f}" for by_dish in masses.values())
        lines.append(f"{dish_id[:40]:40} {grams:8.1f} {row}")
    table_g, fitted_g, left_out_g = (
        mean(abs(by_dish[dish_id] - grams) for dish_id, grams in weighed.items())
        for by_dish in masses.values()
    )
    lines.append(
        f"\nMass error on {len(weighed)} Dishes: {table_g:.1f} g with the table's densities, "
        f"{fitted_g:.1f} g with the fitted ones on the Dishes they were fitted on, and "
        f"{left_out_g:.1f} g with each Dish left out of its own fit, which is what to expect "
        "on a new Dish."
    )
    groups = _shared_servings(servings)
    alone = sorted(
        entry
        for entry, used in fit.used.items()
        if len({groups[serving.dish_id] for serving in used}) < 2
    )
    if alone:
        lines.append(
            "Weighed as one serving only, so left out they take the table's density: "
            + ", ".join(alone)
        )
    return "\n".join(lines)
