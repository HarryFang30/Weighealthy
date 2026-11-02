"""The interface every segmenter implements, and how instance masks become Food Masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from weighealthy.domain import View, ViewMasks


class Segmenter(Protocol):
    def segment(self, view: View, food_names: Sequence[str], find_card: bool = False) -> ViewMasks:
        """Return a mask per detected Food Item, plus the Vessel and, if asked, the MCard."""
        ...


@dataclass(frozen=True)
class ScoredMask:
    mask: np.ndarray
    score: float


def merge_instances(masks: np.ndarray, scores: np.ndarray) -> ScoredMask | None:
    """Merge the instances of one prompt, shape (N, H, W), into a single mask."""
    if len(masks) == 0:
        return None
    return ScoredMask(masks.any(axis=0), float(scores.max()))


def exclusive_food_masks(candidates: Mapping[str, ScoredMask]) -> dict[str, np.ndarray]:
    """Give each pixel claimed by several foods to the highest-scoring one."""
    ordered = sorted(candidates.items(), key=lambda item: item[1].score, reverse=True)
    claimed: np.ndarray | None = None
    result: dict[str, np.ndarray] = {}
    for name, candidate in ordered:
        mask = candidate.mask if claimed is None else candidate.mask & ~claimed
        result[name] = mask
        claimed = mask if claimed is None else claimed | mask
    return {name: result[name] for name in candidates}
