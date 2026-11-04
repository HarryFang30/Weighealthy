"""Error metrics, defined as in Nutrition5k's compute_eval_statistics.py.

MAE% is the mean absolute error divided by the mean ground truth of the evaluated Dishes, not the
mean of per-Dish percentages.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from weighealthy.data.nutrition5k import DishLabel

METRIC_FIELDS = ("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g")
BOOTSTRAP_SAMPLES = 2000
UNKNOWN_GROUP = "unknown"


def truth_frame(labels: Mapping[str, DishLabel], dish_ids: Iterable[str]) -> pd.DataFrame:
    """Return ground-truth totals indexed by dish_id."""
    rows = [
        {
            "dish_id": dish_id,
            "mass_g": labels[dish_id].mass_g,
            "energy_kcal": labels[dish_id].energy_kcal,
            "fat_g": labels[dish_id].fat_g,
            "carb_g": labels[dish_id].carb_g,
            "protein_g": labels[dish_id].protein_g,
        }
        for dish_id in dish_ids
    ]
    return pd.DataFrame(rows).set_index("dish_id")


def error_metrics(predicted: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """Return MAE and MAE% per field over the Dishes present in both frames."""
    shared = predicted.index.intersection(truth.index)
    metrics: dict[str, float] = {"dishes": float(len(shared))}
    for field in METRIC_FIELDS:
        if field not in predicted or field not in truth:
            continue
        errors = (predicted.loc[shared, field] - truth.loc[shared, field]).abs()
        metrics[f"{field}_mae"] = float(errors.mean())
        metrics[f"{field}_mae_pct"] = float(errors.mean() / truth.loc[shared, field].mean() * 100)
    if "failed" in predicted:
        metrics["failure_rate"] = float(predicted.loc[shared, "failed"].astype(bool).mean())
    return metrics


def food_errors(
    records: Iterable[dict],
    labels: Mapping[str, DishLabel],
    groups: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compare each Vocabulary entry's estimated mass with the grams of its Ingredients.

    Ingredients match Vocabulary entries by name. A Food Item that matches no Ingredient, and an
    Ingredient that no Food Item names, count in full, so Ingredients no View shows, such as oil,
    set a floor. Returns, per Dish, food_error_g summed over entries, true_g, and recognized_share:
    the share of the true mass whose entry was named.

    Given each entry's food group, group_split_error is half the summed difference between the
    estimated and the true share of each group: 0 for a perfect split and 1 for no overlap,
    whatever the Dish total.
    """
    rows = []
    for record in records:
        estimated: dict[str, float] = defaultdict(float)
        for food in record["foods"]:
            estimated[food["label"]["vocabulary_entry"]] += food["mass_g"]
        true: dict[str, float] = defaultdict(float)
        for ingredient in labels[record["dish_id"]].ingredients:
            true[ingredient.name] += ingredient.grams
        total = sum(true.values())
        split = (
            {} if groups is None else {"group_split_error": _split_error(estimated, true, groups)}
        )
        rows.append(
            {
                **split,
                "dish_id": record["dish_id"],
                "food_error_g": sum(
                    abs(estimated.get(entry, 0.0) - true.get(entry, 0.0))
                    for entry in estimated.keys() | true.keys()
                ),
                "true_g": total,
                "recognized_share": (
                    sum(grams for entry, grams in true.items() if entry in estimated) / total
                    if total
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).set_index("dish_id")


def food_metrics(
    records: Iterable[dict],
    labels: Mapping[str, DishLabel],
    groups: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Return the mean per-food error, as grams and as a percentage of the mean true mass."""
    errors = food_errors(records, labels, groups)
    metrics = {
        "food_error_g": float(errors["food_error_g"].mean()),
        "food_error_pct": float(errors["food_error_g"].mean() / errors["true_g"].mean() * 100),
        "recognized_share": float(errors["recognized_share"].mean()),
    }
    if groups is not None:
        metrics["group_split_error"] = float(errors["group_split_error"].mean())
    return metrics


def split_error(estimated: Mapping[str, float], true: Mapping[str, float]) -> float:
    """Half the summed difference between estimated and true mass shares, food by food.

    It is the share of a Dish's mass placed on the wrong food: 0 for a perfect split and 1 for no
    overlap, whatever the Dish total. A Dish with no estimated mass scores 1.
    """
    shares = []
    for masses in (estimated, true):
        total = sum(masses.values())
        if total <= 0:
            return 1.0
        shares.append({food: grams / total for food, grams in masses.items()})
    estimated_shares, true_shares = shares
    return 0.5 * sum(
        abs(estimated_shares.get(food, 0.0) - true_shares.get(food, 0.0))
        for food in estimated_shares.keys() | true_shares.keys()
    )


def _split_error(
    estimated: Mapping[str, float], true: Mapping[str, float], groups: Mapping[str, str]
) -> float:
    """The split error between food groups rather than entries."""
    by_group = []
    for masses in (estimated, true):
        sums: dict[str, float] = defaultdict(float)
        for entry, grams in masses.items():
            sums[groups.get(entry, UNKNOWN_GROUP)] += grams
        by_group.append(sums)
    return split_error(*by_group)


def paired_difference(
    predicted_a: pd.DataFrame,
    predicted_b: pd.DataFrame,
    truth: pd.DataFrame,
    field: str,
    seed: int = 0,
) -> dict[str, float]:
    """Compare two sets of Estimates on the same Dishes with a paired bootstrap.

    The difference is MAE of A minus MAE of B, so a negative value means A is more accurate.
    """
    shared = predicted_a.index.intersection(predicted_b.index).intersection(truth.index)
    errors_a = (predicted_a.loc[shared, field] - truth.loc[shared, field]).abs().to_numpy()
    errors_b = (predicted_b.loc[shared, field] - truth.loc[shared, field]).abs().to_numpy()
    differences = errors_a - errors_b

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(differences), (BOOTSTRAP_SAMPLES, len(differences)))
    resampled = differences[draws].mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "dishes": float(len(shared)),
        "difference": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def metrics_table(rows: Mapping[str, Mapping[str, float]]) -> str:
    """Format named metric results as a Markdown table."""
    per_food = any("food_error_g" in metrics for metrics in rows.values())
    header = (
        "| Run | Dishes | Mass MAE (g) | Mass MAE% | Energy MAE (kcal) | Energy MAE% | Failures |"
    )
    lines = [
        header + (" Per-food error (g) | Group split |" if per_food else ""),
        "|---|---|---|---|---|---|---|" + ("---|---|" if per_food else ""),
    ]
    for name, metrics in rows.items():
        line = (
            f"| {name} | {metrics['dishes']:.0f} "
            f"| {metrics['mass_g_mae']:.1f} | {metrics['mass_g_mae_pct']:.1f}% "
            f"| {metrics['energy_kcal_mae']:.1f} | {metrics['energy_kcal_mae_pct']:.1f}% "
            f"| {metrics.get('failure_rate', 0.0) * 100:.1f}% |"
        )
        if per_food:
            food_error = metrics.get("food_error_g")
            split = metrics.get("group_split_error")
            line += f" {food_error:.1f} |" if food_error is not None else " - |"
            line += f" {split:.3f} |" if split is not None else " - |"
        lines.append(line)
    return "\n".join(lines)
