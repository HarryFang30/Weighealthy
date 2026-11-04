"""Fit Effective Density and a Dish-level correction on training Dishes.

Effective Density comes from Dishes dominated by one Ingredient: its mass divided by the Food
Volume measured there. It absorbs air gaps and geometry bias, so it is only valid for the pipeline
configuration it was fitted on. The linear correction then accounts for what no View shows, such
as oil and dressing. It is fitted by least absolute deviation, the loss the metrics measure.

When a run holds Direct Estimates, a second correction weighs the measured totals against them,
which gives the Fused Estimate. A Dish without a Direct Estimate keeps the linear correction.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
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
    # Weights on the measured total and on the Direct Estimate, then an intercept.
    fused_mass: tuple[float, float, float] | None = None
    fused_energy: tuple[float, float, float] | None = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        values = json.loads(path.read_text())
        for name in ("fused_mass", "fused_energy"):
            if values.get(name) is not None:
                values[name] = tuple(values[name])
        return cls(**values)


def fit_calibration(
    records: Iterable[dict], labels: Mapping[str, DishLabel], table: FoodTable, fuse: bool = True
) -> Calibration:
    """Fit on the successful Dishes. With fuse, those with a Direct Estimate fit the fusion."""
    records = [record for record in records if not record["failed"]]
    if len(records) < MIN_CALIBRATION_DISHES:
        raise ValueError(f"Calibration needs successful Estimates; this run has {len(records)}.")

    densities = fit_effective_densities(records, labels, table)
    measured = apply_calibration(records, Calibration(densities), table)
    mass_slope, mass_intercept = _fit_correction(measured, labels, "mass_g", fused=False)
    energy_slope, energy_intercept = _fit_correction(measured, labels, "energy_kcal", fused=False)
    calibration = Calibration(densities, mass_slope, mass_intercept, energy_slope, energy_intercept)

    with_direct = [record for record in measured if record.get("direct") is not None]
    if not fuse or len(with_direct) < MIN_CALIBRATION_DISHES:
        return calibration
    return replace(
        calibration,
        fused_mass=_fit_correction(with_direct, labels, "mass_g", fused=True),
        fused_energy=_fit_correction(with_direct, labels, "energy_kcal", fused=True),
    )


def fit_effective_densities(
    records: Iterable[dict], labels: Mapping[str, DishLabel], table: FoodTable
) -> dict[str, float]:
    """Measure entries with enough dominant Dishes; others take their food group's median."""
    return _fit_densities(records, labels, {name: name for name in table.names}, table)


def fit_item_densities(
    records: Iterable[dict],
    labels: Mapping[str, DishLabel],
    item_of: Mapping[str, str],
    table: FoodTable,
) -> dict[str, float]:
    """Effective Density per Menu Item, given each Vocabulary entry's item.

    A Dish dominated by any entry of an item counts toward that item, so near-identical entries
    share one density and more Dishes measure it.
    """
    return _fit_densities(records, labels, item_of, table)


def _fit_densities(
    records: Iterable[dict],
    labels: Mapping[str, DishLabel],
    key_of: Mapping[str, str],
    table: FoodTable,
) -> dict[str, float]:
    samples: dict[str, list[float]] = defaultdict(list)
    for record in records:
        label = labels[record["dish_id"]]
        volume = sum(food["volume_ml"] for food in record["foods"])
        if not label.ingredients or volume < MIN_VOLUME_ML:
            continue
        main = max(label.ingredients, key=lambda ingredient: ingredient.grams)
        if main.grams / label.mass_g >= DOMINANT_SHARE and main.name in key_of:
            samples[key_of[main.name]].append(label.mass_g / volume)

    measured = {
        key: float(np.clip(median(values), *DENSITY_RANGE))
        for key, values in samples.items()
        if len(values) >= MIN_DOMINANT_DISHES
    }
    group_of = {}
    for entry, key in key_of.items():
        group_of.setdefault(key, table.record(entry).group)
    by_group: dict[str, list[float]] = defaultdict(list)
    for key, density in measured.items():
        by_group[group_of[key]].append(density)
    group_density = {group: median(values) for group, values in by_group.items()}

    densities = {}
    for key, group in group_of.items():
        if key in measured:
            densities[key] = measured[key]
        elif group in group_density:
            densities[key] = group_density[group]
    return densities


def apply_calibration(
    records: Iterable[dict], calibration: Calibration, table: FoodTable
) -> list[dict]:
    """Recompute Food Item and Dish totals from stored Food Volumes without re-running any model.

    The Dish-level correction applies to the Dish totals only, so Food Items keep the masses that
    Effective Density gives.
    """
    adjusted = table.with_densities(calibration.densities)
    results = []
    for record in records:
        totals = dict.fromkeys(("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g"), 0.0)
        foods = []
        for food in record["foods"]:
            entry = adjusted.record(food["label"]["vocabulary_entry"])
            mass = food["volume_ml"] * entry.density_g_per_ml
            amounts = {
                "mass_g": mass,
                "energy_kcal": mass * entry.energy_kcal_per_g,
                "fat_g": mass * entry.fat_g_per_g,
                "carb_g": mass * entry.carb_g_per_g,
                "protein_g": mass * entry.protein_g_per_g,
            }
            foods.append({**food, **amounts})
            for field, amount in amounts.items():
                totals[field] += amount
        if not record["failed"]:
            totals["mass_g"], totals["energy_kcal"] = _correct(
                calibration, totals, record.get("direct")
            )
        results.append({**record, **totals, "foods": foods})
    return results


def fit_scale_factor(
    records: Iterable[dict],
    labels: Mapping[str, DishLabel],
    calibration: Calibration,
    table: FoodTable,
) -> Calibration:
    """Keep a calibration's densities and fit one factor each for mass and energy.

    This is for Dishes from another capture setup whose scale is only roughly known: like a Rig
    constant, one number per total corrects it. Each factor is fitted by least absolute deviation.
    """
    measured = apply_calibration(
        [record for record in records if not record["failed"]],
        Calibration(calibration.densities),
        table,
    )
    if len(measured) < MIN_CALIBRATION_DISHES:
        raise ValueError(f"A factor needs successful Estimates; these Dishes have {len(measured)}.")
    factors = {
        field: _lad_factor(
            [record[field] for record in measured],
            [getattr(labels[record["dish_id"]], field) for record in measured],
        )
        for field in ("mass_g", "energy_kcal")
    }
    return Calibration(
        calibration.densities, mass_slope=factors["mass_g"], energy_slope=factors["energy_kcal"]
    )


def _lad_factor(predicted: list[float], truth: list[float]) -> float:
    """Fit truth = factor * predicted by least absolute deviation: a weighted median of ratios."""
    predicted, truth = np.asarray(predicted), np.asarray(truth)
    keep = predicted > 0
    ratios, weights = truth[keep] / predicted[keep], predicted[keep]
    order = np.argsort(ratios)
    cumulative = np.cumsum(weights[order])
    return float(ratios[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def _correct(
    calibration: Calibration, measured: Mapping[str, float], direct: Mapping[str, float] | None
) -> tuple[float, float]:
    """Return the corrected mass and energy, fused when both fusion and a Direct Estimate exist."""
    if calibration.fused_mass is not None and direct is not None:
        mass = np.dot(calibration.fused_mass, [measured["mass_g"], direct["mass_g"], 1.0])
        energy = np.dot(
            calibration.fused_energy, [measured["energy_kcal"], direct["energy_kcal"], 1.0]
        )
    else:
        mass = calibration.mass_slope * measured["mass_g"] + calibration.mass_intercept
        energy = calibration.energy_slope * measured["energy_kcal"] + calibration.energy_intercept
    return max(0.0, float(mass)), max(0.0, float(energy))


def _fit_correction(
    records: list[dict], labels: Mapping[str, DishLabel], field: str, fused: bool
) -> tuple[float, ...]:
    """Fit a label total from the measured one, and from the Direct Estimate too when fused."""
    inputs = [
        [record[field], record["direct"][field]] if fused else [record[field]] for record in records
    ]
    truth = [getattr(labels[record["dish_id"]], field) for record in records]
    return _fit_lad(np.array(inputs), truth)


def _fit_lad(inputs: np.ndarray, truth: list[float]) -> tuple[float, ...]:
    """Fit truth = inputs @ weights + intercept by least absolute deviation.

    A few Dishes with very large errors would pull a least-squares fit away from the rest.
    Returns the weights, then the intercept.
    """
    count = len(truth)
    design = sparse.csr_matrix(np.column_stack([inputs, np.ones(count)]))
    width = design.shape[1]
    # Each residual is split into a positive and a negative part, and their sum is minimized.
    identity = sparse.identity(count)
    result = linprog(
        np.r_[np.zeros(width), np.ones(2 * count)],
        A_eq=sparse.hstack([design, identity, -identity]),
        b_eq=truth,
        bounds=[(None, None)] * width + [(0, None)] * (2 * count),
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Could not fit the correction: {result.message}")
    return tuple(float(value) for value in result.x[:width])
