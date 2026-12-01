"""The estimation pipeline: recognize, segment, reconstruct, then measure.

It can also ask the vision-language model for a Direct Estimate, which a calibration may combine
with the measured totals.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from weighealthy.domain import (
    DirectEstimate,
    Dish,
    DishError,
    DishEstimate,
    FoodLabel,
    Reconstruction,
    View,
    ViewKind,
    ViewMasks,
)
from weighealthy.estimation.food_table import FoodTable
from weighealthy.estimation.nutrition import estimate_dish
from weighealthy.estimation.points import CONFIDENCE_QUANTILE, collect_points
from weighealthy.estimation.support import (
    fit_dish_frame,
    fit_support_surface,
    settle_under_food,
)
from weighealthy.estimation.volume import CELL_SIZE_M, integrate_food_volumes
from weighealthy.pipeline.cache import NoCache, StageCache, stage_key
from weighealthy.recognition.base import DirectEstimator, RecognitionError, Recognizer
from weighealthy.recognition.given import GivenFoods
from weighealthy.recognition.vocabulary import Vocabulary
from weighealthy.reconstruction.base import Reconstructor
from weighealthy.scale.base import ScaleAnchor
from weighealthy.segmentation.base import Segmenter


class DishEstimator(Protocol):
    """Anything that produces an Estimate for a Dish, such as the pipeline or a baseline."""

    def estimate(self, dish: Dish) -> DishEstimate: ...


@dataclass(frozen=True)
class PipelineResult:
    estimate: DishEstimate
    labels: tuple[FoodLabel, ...]
    masks: dict[str, ViewMasks]
    reconstruction: Reconstruction


class Pipeline:
    def __init__(
        self,
        recognizer: Recognizer,
        segmenter: Segmenter,
        reconstructor: Reconstructor,
        anchor: ScaleAnchor,
        table: FoodTable,
        cell_size_m: float = CELL_SIZE_M,
        confidence_quantile: float = CONFIDENCE_QUANTILE,
        find_card: bool = False,
        cache: StageCache | NoCache | None = None,
        recognizer_key: str = "",
        segmenter_key: str = "",
        direct: DirectEstimator | None = None,
        direct_key: str = "",
    ) -> None:
        self._recognizer = recognizer
        self._segmenter = segmenter
        self._reconstructor = reconstructor
        self._anchor = anchor
        self._table = table
        self._vocabulary = Vocabulary(table.names)
        self._cell_size_m = cell_size_m
        self._confidence_quantile = confidence_quantile
        self._find_card = find_card
        self._cache = cache or NoCache()
        self._recognizer_key = recognizer_key
        self._segmenter_key = segmenter_key
        self._direct = direct
        self._direct_key = direct_key

    def with_foods(self, names: Iterable[str]) -> Pipeline:
        """Return a pipeline that takes these foods as named, on this one's loaded models."""
        given = GivenFoods(names)
        named = copy.copy(self)
        named._recognizer = given
        named._recognizer_key = given.cache_key
        return named

    def with_confidence_quantile(self, quantile: float) -> Pipeline:
        """Return a pipeline that keeps the points from this quantile up, on the same models."""
        filtered = copy.copy(self)
        filtered._confidence_quantile = quantile
        return filtered

    def estimate(self, dish: Dish) -> DishEstimate:
        return self.run(dish).estimate

    def segment_view(self, view: View, food_names: Sequence[str]) -> ViewMasks:
        """Segment one View for these foods, as run would, before the Dish's other Views exist."""
        return self._segmenter.segment(view, list(food_names), self._find_card)

    def run(self, dish: Dish, segmented: Mapping[str, ViewMasks] | None = None) -> PipelineResult:
        """Estimate a Dish.

        segmented holds Food Masks that segment_view already found, by View ID, for the foods
        this pipeline names. Those Views are not segmented again.
        """
        segmented = segmented or {}
        view_ids = [view.id for view in dish.views]
        names = self._cache.food_names(
            dish.id,
            stage_key(model=self._recognizer_key, views=view_ids),
            lambda: self._recognizer.recognize(dish.views),
        )
        labels = tuple(FoodLabel(name, self._vocabulary.match(name)) for name in names)
        direct = None
        if self._direct is not None:
            direct = self._cache.direct_estimate(
                dish.id,
                stage_key(model=self._direct_key, views=view_ids),
                lambda: self._ask_direct(dish),
            )
        masks = self._cache.masks(
            dish.id,
            stage_key(model=self._segmenter_key, names=names, views=view_ids, card=self._find_card),
            lambda: {
                view.id: segmented[view.id]
                if view.id in segmented
                else self._segmenter.segment(view, names, self._find_card)
                for view in dish.views
            },
        )

        if not any(view_masks.foods for view_masks in masks.values()):
            raise DishError(f"No food found in any View. Recognized: {names}")

        reconstruction = self._reconstructor.reconstruct(dish.views)
        meters_per_unit = self._anchor.meters_per_unit(reconstruction, masks)
        points = collect_points(
            reconstruction,
            masks,
            meters_per_unit,
            self._confidence_quantile,
            _measured_views(dish, masks),
        )
        frame = fit_dish_frame(points.support, points.camera_centers)
        local_foods = {name: frame.to_local(found) for name, found in points.foods.items()}
        surface = settle_under_food(
            fit_support_surface(frame.to_local(points.support), local_foods.values()),
            local_foods.values(),
        )
        volumes = integrate_food_volumes(local_foods, surface, self._cell_size_m)
        return PipelineResult(
            estimate=replace(estimate_dish(dish.id, labels, volumes, self._table), direct=direct),
            labels=labels,
            masks=masks,
            reconstruction=reconstruction,
        )

    def _ask_direct(self, dish: Dish) -> DirectEstimate | None:
        """Return None for an unreadable answer: the measured totals still stand on their own."""
        try:
            return self._direct.estimate_totals(dish.views)
        except RecognitionError:
            return None


def _measured_views(dish: Dish, masks: dict[str, ViewMasks]) -> list[str] | None:
    """Measure on the Top-down View when it shows food, otherwise on every View."""
    top = [
        view.id for view in dish.views if view.kind is ViewKind.TOP_DOWN and masks[view.id].foods
    ]
    return top or None
