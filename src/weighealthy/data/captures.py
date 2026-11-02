"""Read self-captured Dishes photographed with an MCard.

Layout:

    captures/labels.csv              dish_id,mass_g,energy_kcal (energy_kcal may be empty)
    captures/<dish_id>/top.jpg       Top-down View
    captures/<dish_id>/views/*.jpg   Side Views
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from weighealthy.domain import Dish, View, ViewKind

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class CaptureLabel:
    dish_id: str
    mass_g: float
    energy_kcal: float | None


def load_capture(dish_dir: Path, include_top_down: bool = True, include_side: bool = True) -> Dish:
    """Build a Dish from one capture directory."""
    views: list[View] = []
    top = dish_dir / "top.jpg"
    if include_top_down and top.exists():
        views.append(View(id="top", path=top, kind=ViewKind.TOP_DOWN))
    if include_side:
        views.extend(
            View(id=path.stem, path=path, kind=ViewKind.SIDE)
            for path in sorted((dish_dir / "views").glob("*"))
            if path.suffix.lower() in IMAGE_SUFFIXES
        )
    return Dish(id=dish_dir.name, views=tuple(views))


def load_capture_labels(captures_dir: Path) -> dict[str, CaptureLabel]:
    with open(captures_dir / "labels.csv", newline="") as handle:
        return {
            row["dish_id"]: CaptureLabel(
                dish_id=row["dish_id"],
                mass_g=float(row["mass_g"]),
                energy_kcal=float(row["energy_kcal"]) if row["energy_kcal"] else None,
            )
            for row in csv.DictReader(handle)
        }
