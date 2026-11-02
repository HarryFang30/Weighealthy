"""Fit Effective Density and a Dish-level correction on training Dishes.

Effective Density comes from Dishes dominated by one Ingredient: its mass divided by the Food
Volume measured there. It absorbs air gaps and geometry bias, so it is only valid for the pipeline
configuration it was fitted on. The linear correction then accounts for what no View shows, such
as oil and dressing. It is fitted by least absolute deviation, the loss the metrics measure.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from weighealthy.data.nutrition5k import DishLabel
from weighealthy.estimation.food_table import FoodTable

DOMINANT_SHARE = 0.8
MIN_DOMINANT_DISHES = 3
MIN_VOLUME_ML = 1.0
DENSITY_RANGE = (0.02, 1.6)
MIN_CALIBRATION_DISHES = 2


@dataclass(frozen=True)
class Calibration:
    densities: dict[str, float]
    mass_slope: float = 1.0
    mass_intercept: float = 0.0
    energy_slope: float = 1.0
    energy_intercept: float = 0.0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls(**json.loads(path.read_text()))


def fit_calibration(
    records: Iterable[dict], labels: Mapping[str, DishLabel], table: FoodTable
) -> Calibration:
    records = [record for record in records if not record["failed"]]
    if len(records) < MIN_CALIBRATION_DISHES:
        raise ValueError(f"Calibration needs successful Estimates; this run has {len(records)}.")

    densities = fit_effective_densities(records, labels, table)
    calibrated = apply_calibration(records, Calibration(densities), table)

    mass_slope, mass_intercept = _fit_line(
        [r["mass_g"] for r in calibrated], [labels[r["dish_id"]].mass_g for r in calibrated]
    )
    energy_slope, energy_intercept = _fit_line(
        [r["energy_kcal"] for r in calibrated],
        [labels[r["dish_id"]].energy_kcal for r in calibrated],
    )
    return Calibration(densities, mass_slope, mass_intercept, energy_slope, energy_intercept)


def fit_effective_densities(
    records: Iterable[dict], labels: Mapping[str, DishLabel], table: FoodTable
) -> dict[str, float]:
    """Measure entries with enough dominant Dishes; others take their food group's median."""
    samples: dict[str, list[float]] = defaultdict(list)
    for record in records:
        label = labels[record["dish_id"]]
        volume = sum(food["volume_ml"] for food in record["foods"])
        if not label.ingredients or volume < MIN_VOLUME_ML:
            continue
        main = max(label.ingredients, key=lambda ingredient: ingredient.grams)
        if main.grams / label.mass_g >= DOMINANT_SHARE:
            samples[main.name].append(label.mass_g / volume)

    measured = {
        name: float(np.clip(median(values), *DENSITY_RANGE))
        for name, values in samples.items()
        if len(values) >= MIN_DOMINANT_DISHES
    }
    by_group: dict[str, list[float]] = defaultdict(list)
    for name, density in measured.items():
        by_group[table.record(name).group].append(density)
    group_density = {group: median(values) for group, values in by_group.items()}

    densities = {}
    for name in table.names:
        if name in measured:
            densities[name] = measured[name]
        elif table.record(name).group in group_density:
            densities[name] = group_density[table.record(name).group]
    return densities


def apply_calibration(
    records: Iterable[dict], calibration: Calibration, table: FoodTable
) -> list[dict]:
    """Recompute Dish totals from stored Food Volumes without re-running any model."""
    adjusted = table.with_densities(calibration.densities)
    results = []
    for record in records:
        totals = dict.fromkeys(("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g"), 0.0)
        for food in record["foods"]:
            entry = adjusted.record(food["label"]["vocabulary_entry"])
            mass = food["volume_ml"] * entry.density_g_per_ml
            totals["mass_g"] += mass
            totals["energy_kcal"] += mass * entry.energy_kcal_per_g
            totals["fat_g"] += mass * entry.fat_g_per_g
            totals["carb_g"] += mass * entry.carb_g_per_g
            totals["protein_g"] += mass * entry.protein_g_per_g
        if not record["failed"]:
            totals["mass_g"] = max(
                0.0, calibration.mass_slope * totals["mass_g"] + calibration.mass_intercept
            )
            totals["energy_kcal"] = max(
                0.0,
                calibration.energy_slope * totals["energy_kcal"] + calibration.energy_intercept,
            )
        results.append({**record, **totals})
    return results


def _fit_line(predicted: list[float], truth: list[float]) -> tuple[float, float]:
    """Fit truth = slope * predicted + intercept by least absolute deviation.

    A few Dishes with very large errors would pull a least-squares line away from the rest.
    """
    count = len(truth)
    design = sparse.csr_matrix(np.column_stack([predicted, np.ones(count)]))
    # Each residual is split into a positive and a negative part, and their sum is minimized.
    identity = sparse.identity(count)
    result = linprog(
        np.r_[0.0, 0.0, np.ones(2 * count)],
        A_eq=sparse.hstack([design, identity, -identity]),
        b_eq=truth,
        bounds=[(None, None)] * 2 + [(0, None)] * (2 * count),
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Could not fit the correction: {result.message}")
    slope, intercept = result.x[:2]
    return float(slope), float(intercept)
