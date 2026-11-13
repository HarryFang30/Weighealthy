"""Core types shared by every pipeline stage. Terms follow GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np

# The Vocabulary entry of a food name that matches none; it takes typical values.
UNKNOWN = "unknown"
# The totals that an Estimate and a label both state, in the order results are written.
TOTAL_FIELDS = ("mass_g", "energy_kcal", "fat_g", "carb_g", "protein_g")


class DishError(Exception):
    """A Dish could not be estimated, for a reason worth reporting rather than a bug."""


class ViewKind(StrEnum):
    TOP_DOWN = "top_down"
    SIDE = "side"


@dataclass(frozen=True)
class View:
    """One RGB image of a Dish, stored on disk."""

    id: str
    path: Path
    kind: ViewKind
    # In pixels of the stored image, when the camera's calibration or the photo's EXIF states it.
    focal_length_px: float | None = None


@dataclass(frozen=True)
class ViewSetSpec:
    """Which Views of a Dish to process."""

    top_down: bool
    side_count: int


@dataclass(frozen=True)
class Dish:
    """A Dish with the Views selected for processing."""

    id: str
    views: tuple[View, ...]


@dataclass(frozen=True)
class FoodLabel:
    """A Food Item named by the recognizer and its matching Vocabulary entry."""

    name: str
    vocabulary_entry: str


@dataclass(frozen=True)
class ViewMasks:
    """Boolean masks for one View, each with the shape of the original image."""

    foods: dict[str, np.ndarray]
    vessel: np.ndarray | None = None
    card: np.ndarray | None = None


@dataclass(frozen=True)
class ReconstructedView:
    """Geometry of one View. All arrays share the (H, W) of the model's depth map."""

    view_id: str
    points: np.ndarray  # (H, W, 3) world coordinates
    depth: np.ndarray  # (H, W) camera-space depth
    confidence: np.ndarray  # (H, W), larger is more reliable
    world_from_camera: np.ndarray  # (4, 4)
    crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) of the original image the map covers


@dataclass(frozen=True)
class Reconstruction:
    """Camera poses and per-View geometry recovered from a View Set."""

    views: tuple[ReconstructedView, ...]
    is_metric: bool = False

    def view(self, view_id: str) -> ReconstructedView:
        return next(v for v in self.views if v.view_id == view_id)

    @property
    def camera_centers(self) -> np.ndarray:
        return np.stack([v.world_from_camera[:3, 3] for v in self.views])


@dataclass(frozen=True)
class FoodEstimate:
    """Estimate for one Food Item."""

    label: FoodLabel
    volume_ml: float
    mass_g: float
    energy_kcal: float
    fat_g: float
    carb_g: float
    protein_g: float


@dataclass(frozen=True)
class DirectEstimate:
    """Dish totals that a vision-language model states from the Views, with no geometry."""

    mass_g: float
    energy_kcal: float


@dataclass(frozen=True)
class DishEstimate:
    """Estimate for a whole Dish, with the Direct Estimate when the pipeline asked for one."""

    dish_id: str
    foods: tuple[FoodEstimate, ...] = field(default=())
    direct: DirectEstimate | None = None

    @property
    def mass_g(self) -> float:
        return sum(food.mass_g for food in self.foods)

    @property
    def energy_kcal(self) -> float:
        return sum(food.energy_kcal for food in self.foods)

    @property
    def fat_g(self) -> float:
        return sum(food.fat_g for food in self.foods)

    @property
    def carb_g(self) -> float:
        return sum(food.carb_g for food in self.foods)

    @property
    def protein_g(self) -> float:
        return sum(food.protein_g for food in self.foods)
