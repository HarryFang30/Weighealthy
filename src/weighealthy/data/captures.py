"""Read self-captured Dishes photographed with an MCard.

Layout:

    captures/labels.csv              dish_id,mass_g,energy_kcal (energy_kcal may be empty)
    captures/foods.csv               dish_id,food,grams,names and, optionally, set
                                     (only when foods were weighed apart)
    captures/<dish_id>/top.jpg       Top-down View
    captures/<dish_id>/views/*.jpg   Side Views

Each View takes its focal length from the photo's EXIF when the camera wrote one.

foods.csv has one row per food weighed on its own. `names` holds the names that food is given to
the pipeline under, separated by semicolons; left out, it is `food` with spaces for underscores.
`set` names the part of a dataset the Dish belongs to, such as its calibration or test Dishes.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import ExifTags, Image

from weighealthy.domain import Dish, View, ViewKind, ViewSetSpec

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# A 35 mm equivalent focal length is stated for the 43.3 mm diagonal of a 36 by 24 mm frame.
FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)


@dataclass(frozen=True)
class CaptureLabel:
    dish_id: str
    mass_g: float
    energy_kcal: float | None


@dataclass(frozen=True)
class WeighedFood:
    """A food weighed on its own, with the names the pipeline is given for it."""

    food: str
    grams: float
    names: tuple[str, ...]
    # The part of its dataset the Dish belongs to, when foods.csv states one.
    set: str = ""


def load_capture(dish_dir: Path, views: ViewSetSpec | None = None) -> Dish:
    """Build a Dish from one capture directory, with every View unless a spec leaves some out.

    A capture holds as many Side Views as were photographed, so a spec that asks for any takes
    them all.
    """
    include_top_down = views is None or views.top_down
    include_side = views is None or views.side_count != 0
    selected: list[View] = []
    top = dish_dir / "top.jpg"
    if include_top_down and top.exists():
        selected.append(
            View(
                id="top",
                path=top,
                kind=ViewKind.TOP_DOWN,
                focal_length_px=exif_focal_length_px(top),
            )
        )
    if include_side:
        selected.extend(
            View(
                id=path.stem,
                path=path,
                kind=ViewKind.SIDE,
                focal_length_px=exif_focal_length_px(path),
            )
            for path in sorted((dish_dir / "views").glob("*"))
            if path.suffix.lower() in IMAGE_SUFFIXES
        )
    return Dish(id=dish_dir.name, views=tuple(selected))


def exif_focal_length_px(path: Path) -> float | None:
    """Return a photo's focal length in pixels from its EXIF 35 mm equivalent, or None."""
    try:
        with Image.open(path) as image:
            exif = image.getexif().get_ifd(ExifTags.IFD.Exif)
            equivalent_mm = exif.get(ExifTags.Base.FocalLengthIn35mmFilm)
            diagonal_px = math.hypot(*image.size)
    except OSError:
        return None
    if not equivalent_mm:
        return None
    return float(equivalent_mm) * diagonal_px / FULL_FRAME_DIAGONAL_MM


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


def load_weighed_foods(captures_dir: Path) -> dict[str, list[WeighedFood]]:
    """Read foods.csv: each Dish's foods as they were weighed one by one."""
    foods: dict[str, list[WeighedFood]] = {}
    with open(captures_dir / "foods.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            names = row.get("names") or row["food"].replace("_", " ")
            foods.setdefault(row["dish_id"], []).append(
                WeighedFood(
                    food=row["food"],
                    grams=float(row["grams"]),
                    names=tuple(name.strip().lower() for name in names.split(";") if name.strip()),
                    set=row.get("set") or "",
                )
            )
    return foods
