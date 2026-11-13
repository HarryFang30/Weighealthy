"""Read Nutrition5k labels, official splits and imagery from a local copy."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image

from weighealthy.data.side_views import extract_side_views
from weighealthy.domain import Dish, View, ViewKind, ViewSetSpec

CAMERAS = ("A", "B", "C", "D")
# The overhead depth image, stored next to the Top-down View's color image.
DEPTH_FILENAME = "depth_raw.png"
INGREDIENT_FIELDS = 7
METADATA_FILES = ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv")
# Measured by scripts/audit_side_orientation.py: all four cameras flip between
# 2019-07-03 and 2019-07-08.
SIDE_CAMERAS_UPRIGHT_SINCE = 1562400000
# The overhead RealSense D435 stores depth in tenths of a millimeter, aligned to its color image.
SENSOR_UNITS_PER_METER = 10_000
MAX_SENSOR_DEPTH_M = 0.6
# Color stream at 640 by 480. The Nutrition5k paper's per-pixel area instead implies 465 px,
# which spreads the sensor's 69 degree 16:9 field of view across the 4:3 image's 640 pixels.
SENSOR_FOCAL_PX = 615.0


class OfficialSplit(StrEnum):
    RGB_TRAIN = "rgb_train_ids"
    RGB_TEST = "rgb_test_ids"
    DEPTH_TRAIN = "depth_train_ids"
    DEPTH_TEST = "depth_test_ids"


@dataclass(frozen=True)
class IngredientLabel:
    id: str
    name: str
    grams: float
    energy_kcal: float


@dataclass(frozen=True)
class DishLabel:
    dish_id: str
    energy_kcal: float
    mass_g: float
    fat_g: float
    carb_g: float
    protein_g: float
    ingredients: tuple[IngredientLabel, ...]

    @property
    def timestamp(self) -> int:
        return dish_timestamp(self.dish_id)


class Nutrition5k:
    """A local copy of the dataset, laid out as in the public bucket."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def labels(self) -> dict[str, DishLabel]:
        labels: dict[str, DishLabel] = {}
        for filename in METADATA_FILES:
            with open(self.root / "metadata" / filename, newline="") as handle:
                for row in csv.reader(handle):
                    label = _parse_dish_row(row)
                    labels[label.dish_id] = label
        return labels

    def split(self, split: OfficialSplit) -> list[str]:
        path = self.root / "dish_ids" / "splits" / f"{split.value}.txt"
        return path.read_text().split()

    def side_video(self, dish_id: str, camera: str) -> Path:
        return self.root / "imagery" / "side_angles" / dish_id / f"camera_{camera}.h264"

    def top_down_rgb(self, dish_id: str) -> Path:
        return self.root / "imagery" / "realsense_overhead" / dish_id / "rgb.png"

    def top_down_depth(self, dish_id: str) -> Path:
        return self.root / "imagery" / "realsense_overhead" / dish_id / DEPTH_FILENAME

    def has_top_down(self, dish_id: str) -> bool:
        return self.top_down_rgb(dish_id).exists() and self.top_down_depth(dish_id).exists()

    def available_cameras(self, dish_id: str) -> list[str]:
        return [camera for camera in CAMERAS if self.side_video(dish_id, camera).exists()]

    def is_complete(self, dish_id: str) -> bool:
        """A complete Dish has a top-down capture and all four side videos."""
        return self.has_top_down(dish_id) and len(self.available_cameras(dish_id)) == len(CAMERAS)

    def dish(self, dish_id: str, views: ViewSetSpec, views_root: Path) -> Dish:
        """Assemble a Dish, decoding its Side Views into views_root on first use."""
        selected: list[View] = []
        if views.top_down:
            selected.append(
                View("top", self.top_down_rgb(dish_id), ViewKind.TOP_DOWN, SENSOR_FOCAL_PX)
            )
        if views.side_count:
            output_dir = views_root / dish_id / f"side_{views.side_count}"
            if not output_dir.exists():
                self._extract_side_views(dish_id, views.side_count, output_dir)
            selected.extend(
                View(path.stem, path, ViewKind.SIDE) for path in sorted(output_dir.glob("*.jpg"))
            )
        return Dish(id=dish_id, views=tuple(selected))

    def _extract_side_views(self, dish_id: str, count: int, output_dir: Path) -> None:
        """Write to a temporary directory first, so an interrupted run leaves nothing to reuse."""
        partial = output_dir.with_name(output_dir.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        videos = {c: self.side_video(dish_id, c) for c in self.available_cameras(dish_id)}
        extract_side_views(videos, count, partial, side_views_upside_down(dish_id))
        partial.rename(output_dir)


def dish_timestamp(dish_id: str) -> int:
    """The Unix time a Dish was scanned at, which its ID carries."""
    return int(dish_id.removeprefix("dish_"))


def side_views_upside_down(dish_id: str) -> bool:
    """Side cameras were mounted upside down early in the collection."""
    return dish_timestamp(dish_id) < SIDE_CAMERAS_UPRIGHT_SINCE


def load_sensor_depth(path: Path) -> np.ndarray:
    """Read overhead depth in meters, with 0 where the sensor has no reading."""
    depth = np.asarray(Image.open(path), dtype=np.float32) / SENSOR_UNITS_PER_METER
    depth[depth > MAX_SENSOR_DEPTH_M] = 0
    return depth


def _parse_dish_row(row: list[str]) -> DishLabel:
    dish_id, energy, mass, fat, carb, protein = row[:6]
    ingredient_cells = row[6:]
    ingredients = tuple(
        IngredientLabel(
            id=ingredient_cells[i],
            name=ingredient_cells[i + 1],
            grams=float(ingredient_cells[i + 2]),
            energy_kcal=float(ingredient_cells[i + 3]),
        )
        for i in range(0, len(ingredient_cells), INGREDIENT_FIELDS)
    )
    return DishLabel(
        dish_id=dish_id,
        energy_kcal=float(energy),
        mass_g=float(mass),
        fat_g=float(fat),
        carb_g=float(carb),
        protein_g=float(protein),
        ingredients=ingredients,
    )
