"""The Dishes each experiment runs on: complete Dishes from the official depth split."""

from __future__ import annotations

from enum import StrEnum

from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit
from weighealthy.data.scan_chains import validation_split


class DatasetSplit(StrEnum):
    """The Dishes an experiment runs on. The glossary's Split divides a food region instead."""

    FIT = "fit"
    VAL = "val"
    TEST = "test"


def split_dishes(dataset: Nutrition5k, split: DatasetSplit) -> list[str]:
    """Return complete Dishes, holding out whole Scan Chains of training Dishes for validation."""
    if split is DatasetSplit.TEST:
        return [d for d in dataset.split(OfficialSplit.DEPTH_TEST) if dataset.is_complete(d)]
    fit, val = validation_split(dataset.split(OfficialSplit.DEPTH_TRAIN), dataset.labels())
    chosen = fit if split is DatasetSplit.FIT else val
    return [dish_id for dish_id in chosen if dataset.is_complete(dish_id)]
