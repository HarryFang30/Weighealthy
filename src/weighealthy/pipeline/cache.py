"""Disk cache for the slow stages, so geometry changes do not re-run the models that read images.

Reconstruction is not cached: it takes under a second per Dish and its output is large.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np

from weighealthy.domain import DirectEstimate, ViewMasks

KEY_LENGTH = 16


def stage_key(**settings: object) -> str:
    """Hash the settings that determine a stage's output."""
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:KEY_LENGTH]


class StageCache:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def food_names(self, dish_id: str, key: str, compute: Callable[[], list[str]]) -> list[str]:
        path = self._root / "recognition" / key / f"{dish_id}.json"
        if path.exists():
            return json.loads(path.read_text())
        names = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(names))
        return names

    def direct_estimate(
        self, dish_id: str, key: str, compute: Callable[[], DirectEstimate | None]
    ) -> DirectEstimate | None:
        """An unreadable answer is stored as None, since asking again gives the same answer."""
        path = self._root / "direct" / key / f"{dish_id}.json"
        if path.exists():
            totals = json.loads(path.read_text())
            return DirectEstimate(**totals) if totals is not None else None
        estimate = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(estimate) if estimate is not None else None))
        return estimate

    def masks(
        self, dish_id: str, key: str, compute: Callable[[], dict[str, ViewMasks]]
    ) -> dict[str, ViewMasks]:
        path = self._root / "segmentation" / key / f"{dish_id}.npz"
        if path.exists():
            return _load_masks(path)
        masks = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_masks(path, masks)
        return masks


class NoCache:
    """Compute every stage each time."""

    def food_names(self, dish_id: str, key: str, compute: Callable[[], list[str]]) -> list[str]:
        return compute()

    def direct_estimate(
        self, dish_id: str, key: str, compute: Callable[[], DirectEstimate | None]
    ) -> DirectEstimate | None:
        return compute()

    def masks(
        self, dish_id: str, key: str, compute: Callable[[], dict[str, ViewMasks]]
    ) -> dict[str, ViewMasks]:
        return compute()


def _save_masks(path: Path, masks: Mapping[str, ViewMasks]) -> None:
    arrays: dict[str, np.ndarray] = {}
    for view_id, view_masks in masks.items():
        for name, mask in view_masks.foods.items():
            arrays[f"{view_id}/food/{name}"] = mask
        if view_masks.vessel is not None:
            arrays[f"{view_id}/vessel"] = view_masks.vessel
        if view_masks.card is not None:
            arrays[f"{view_id}/card"] = view_masks.card
        arrays[f"{view_id}/present"] = np.array(True)
    np.savez_compressed(path, **arrays)


def _load_masks(path: Path) -> dict[str, ViewMasks]:
    foods: dict[str, dict[str, np.ndarray]] = {}
    vessels: dict[str, np.ndarray] = {}
    cards: dict[str, np.ndarray] = {}
    with np.load(path) as data:
        for key in data.files:
            view_id, kind, *rest = key.split("/", 2)
            foods.setdefault(view_id, {})
            if kind == "food":
                foods[view_id][rest[0]] = data[key]
            elif kind == "vessel":
                vessels[view_id] = data[key]
            elif kind == "card":
                cards[view_id] = data[key]
    return {
        view_id: ViewMasks(
            foods=foods[view_id], vessel=vessels.get(view_id), card=cards.get(view_id)
        )
        for view_id in foods
    }
