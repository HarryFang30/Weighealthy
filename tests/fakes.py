"""Fake models that let the whole pipeline run without a GPU."""

from __future__ import annotations

from collections.abc import Sequence

from weighealthy.domain import Reconstruction, View, ViewMasks


class FakeRecognizer:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.calls = 0

    def recognize(self, views: Sequence[View]) -> list[str]:
        self.calls += 1
        return self.names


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
