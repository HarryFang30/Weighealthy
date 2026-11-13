"""The interface every segmenter implements, and how instance masks become Food Masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from scipy import ndimage

from weighealthy.domain import View, ViewMasks

# How the food region is divided among the names: "text" keeps each name's detections above a
# score and gives the rest to the nearest one; "softnorm" gives each pixel to the name with the
# most evidence there, scaled to that name's peak. See docs/adr/0014.
SplitRule = Literal["text", "softnorm"]
# A name with no evidence anywhere in the food region keeps this floor instead of its peak, so its
# noise is not scaled up to full evidence.
MIN_EVIDENCE_PEAK = 1e-6
# SAM 3's text encoder is CLIP's, which reads at most 32 tokens with its start and end tokens, and
# its processor does not truncate.
MAX_PROMPT_TOKENS = 32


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


def strongest_instance(masks: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Return the highest-scoring instance of one prompt, shape (N, H, W), or None."""
    if len(masks) == 0:
        return None
    return masks[int(np.argmax(scores))]


def food_masks_in_region(
    detections: Mapping[str, tuple[np.ndarray, np.ndarray]],
    food_region: np.ndarray | None,
    confident_score: float,
) -> dict[str, np.ndarray]:
    """Turn each food name's instances, as (masks, scores), into Food Masks covering food_region.

    A model's score for a specific name varies far more than its score for "food", so the food
    region decides where food is and the names only divide it. Weak instances count only inside the
    region, and any region pixel no name claims joins the nearest Food Mask, or the first name if
    there is none. Otherwise a poorly matched name would lose that food's whole volume.
    """
    candidates = {}
    for name, (masks, scores) in detections.items():
        if len(masks) == 0:
            continue
        kept = masks
        if food_region is not None:
            kept = np.where((scores >= confident_score)[:, None, None], masks, masks & food_region)
        candidates[name] = merge_instances(kept, scores)

    foods = exclusive_food_masks(candidates)
    if food_region is None or not detections:
        return foods

    claimed = np.zeros(food_region.shape, dtype=int)
    names = list(foods)
    for index, name in enumerate(names, start=1):
        claimed[foods[name]] = index
    unclaimed = food_region & (claimed == 0)
    if not claimed.any():
        return {next(iter(detections)): unclaimed} if unclaimed.any() else {}

    nearest = ndimage.distance_transform_edt(
        claimed == 0, return_distances=False, return_indices=True
    )
    owner = claimed[tuple(nearest)]
    for index, name in enumerate(names, start=1):
        foods[name] = foods[name] | (unclaimed & (owner == index))
    return foods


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


def split_by_evidence(
    food_region: np.ndarray, evidence: np.ndarray, food_names: Sequence[str]
) -> dict[str, np.ndarray]:
    """Give every pixel of the food region to the name with the most evidence there.

    evidence holds one map per name, shape (len(food_names), H, W), such as a segmenter's instance
    score times mask probability. Each map is first scaled to its peak inside the food region: the
    recognizer says every name is there, and a segmenter's scores differ between prompts, so a
    name that scores low everywhere still claims the region where it scores best. See
    docs/adr/0014.
    """
    if not food_names or not food_region.any():
        return {}
    peak = evidence[:, food_region].max(axis=1)
    scaled = evidence / np.maximum(peak, MIN_EVIDENCE_PEAK)[:, None, None]
    owner = scaled.argmax(axis=0)
    return {name: food_region & (owner == index) for index, name in enumerate(food_names)}


def fit_prompt(tokenizer, prompt: str, limit: int = MAX_PROMPT_TOKENS) -> str:
    """Drop words from the end of a prompt until the tokenizer fits it in limit tokens."""
    words = prompt.split()
    while len(words) > 1 and len(tokenizer(" ".join(words))["input_ids"]) > limit:
        words.pop()
    return " ".join(words)
