"""The Dishes each experiment runs on: complete Dishes from the official depth split."""

from __future__ import annotations

from enum import StrEnum

from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit
from weighealthy.data.scan_chains import validation_split


class Split(StrEnum):
    FIT = "fit"
    VAL = "val"
    TEST = "test"


def split_dishes(dataset: Nutrition5k, split: Split) -> list[str]:
    """Return complete Dishes, holding out whole Scan Chains of training Dishes for validation."""
    if split is Split.TEST:
        return [d for d in dataset.split(OfficialSplit.DEPTH_TEST) if dataset.is_complete(d)]
    fit, val = validation_split(dataset.split(OfficialSplit.DEPTH_TRAIN), dataset.labels())
    chosen = fit if split is Split.FIT else val
    return [dish_id for dish_id in chosen if dataset.is_complete(dish_id)]
