"""Error metrics, defined as in Nutrition5k's compute_eval_statistics.py.

MAE% is the mean absolute error divided by the mean ground truth of the evaluated Dishes, not the
mean of per-Dish percentages.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from weighealthy.data.nutrition5k import DishLabel

METRIC_FIELDS = ("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g")
BOOTSTRAP_SAMPLES = 2000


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
    lines = [
        "| Run | Dishes | Mass MAE (g) | Mass MAE% | Energy MAE (kcal) | Energy MAE% | Failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, metrics in rows.items():
        lines.append(
            f"| {name} | {metrics['dishes']:.0f} "
            f"| {metrics['mass_g_mae']:.1f} | {metrics['mass_g_mae_pct']:.1f}% "
            f"| {metrics['energy_kcal_mae']:.1f} | {metrics['energy_kcal_mae_pct']:.1f}% "
            f"| {metrics.get('failure_rate', 0.0) * 100:.1f}% |"
        )
    return "\n".join(lines)
