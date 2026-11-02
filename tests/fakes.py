"""Fake models that let the whole pipeline run without a GPU."""

from __future__ import annotations

from collections.abc import Sequence

from weighealthy.domain import DirectEstimate, Reconstruction, View, ViewMasks
from weighealthy.recognition.base import parse_totals


class FakeRecognizer:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.calls = 0

    def recognize(self, views: Sequence[View]) -> list[str]:
        self.calls += 1
        return self.names


class FakeDirectEstimator:
    """Reads its totals from a fixed model answer."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    def estimate_totals(self, views: Sequence[View]) -> DirectEstimate:
        self.calls += 1
        return parse_totals(self.answer)


class FakeSegmenter:
    def __init__(self, masks: dict[str, ViewMasks]) -> None:
        self.masks = masks
        self.calls = 0

    def segment(self, view: View, food_names: Sequence[str], find_card: bool = False) -> ViewMasks:
        self.calls += 1
        return self.masks[view.id]


class FakeReconstructor:
    def __init__(self, reconstruction: Reconstruction) -> None:
        self.reconstruction = reconstruction

    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        return self.reconstruction


class FixedAnchor:
    def __init__(self, meters_per_unit: float) -> None:
        self.value = meters_per_unit

    def meters_per_unit(self, reconstruction, masks) -> float:
        return self.value
