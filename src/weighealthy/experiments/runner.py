"""Run an estimator over many Dishes and store one JSON line per Dish.

A Dish that fails counts as an Estimate of zero rather than being dropped, so failures cannot
flatter the metrics. Running out of GPU memory says nothing about the Dish, so it stops the run
instead. Finished Dishes are skipped when a run is resumed.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from weighealthy.domain import Dish, DishEstimate
from weighealthy.pipeline.pipeline import DishEstimator

PREDICTIONS_GLOB = "predictions*.jsonl"
TOTAL_FIELDS = ("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g")


def shard(dish_ids: Sequence[str], index: int, count: int) -> list[str]:
    """Return one of count disjoint parts, so several GPUs can share a run."""
    return list(dish_ids[index::count])


def run_estimator(
    estimator: DishEstimator,
    dish_ids: Iterable[str],
    make_dish: Callable[[str], Dish],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    finished = set()
    if output_path.exists():
        finished = {json.loads(line)["dish_id"] for line in output_path.read_text().splitlines()}

    with open(output_path, "a") as handle:
        for dish_id in tqdm([d for d in dish_ids if d not in finished]):
            handle.write(json.dumps(_estimate_record(estimator, make_dish, dish_id)) + "\n")
            handle.flush()


def load_records(run_dir: Path) -> list[dict]:
    """Read every prediction in a run directory, keeping one record per Dish."""
    records: dict[str, dict] = {}
    for path in sorted(Path(run_dir).glob(PREDICTIONS_GLOB)):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            records[record["dish_id"]] = record
    return list(records.values())


def totals_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Return Dish totals indexed by dish_id."""
    return pd.DataFrame(records)[["dish_id", *TOTAL_FIELDS, "failed"]].set_index("dish_id")


def _estimate_record(
    estimator: DishEstimator, make_dish: Callable[[str], Dish], dish_id: str
) -> dict:
    try:
        return _to_record(estimator.estimate(make_dish(dish_id)), failed=False, error="")
    except Exception as error:  # noqa: BLE001 - any failure counts as a zero Estimate
        if "out of memory" in str(error).lower():
            raise
        return _to_record(DishEstimate(dish_id), failed=True, error=repr(error))


def _to_record(estimate: DishEstimate, failed: bool, error: str) -> dict:
    return {
        "dish_id": estimate.dish_id,
        **{field: getattr(estimate, field) for field in TOTAL_FIELDS},
        "failed": failed,
        "error": error,
        "foods": [asdict(food) for food in estimate.foods],
        "direct": asdict(estimate.direct) if estimate.direct is not None else None,
    }
