"""Store uploaded photos as a capture folder the pipeline reads.

A phone stores a photo as its sensor saw it and notes the rotation in EXIF, which the models do
not read, so each photo is saved upright. It is also shrunk to the long side at which the first
real captures were measured (scripts/prepare_food_calibration_test.py). The EXIF focal length
survives both.
"""

from __future__ import annotations

import io
import secrets
import time
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from weighealthy.domain import DishError

MAX_SIDE_PX = 2048
JPEG_QUALITY = 92
CAPTURE_ID_PATTERN = r"\d{8}-\d{6}-[0-9a-f]{6}"


class PhotoError(DishError):
    """An uploaded file is not a photo that can be read."""


def save_photo(data: bytes, path: Path) -> None:
    """Save an uploaded photo upright, as a JPEG no longer than MAX_SIDE_PX."""
    try:
        with Image.open(io.BytesIO(data)) as photo:
            upright = ImageOps.exif_transpose(photo)
            exif = upright.getexif()
            upright = upright.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise PhotoError(f"{path.name} is not a photo that can be read.") from error
    upright.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.LANCZOS)
    upright.save(path, "JPEG", quality=JPEG_QUALITY, exif=exif)


def new_capture(root: Path) -> Path:
    """Create an empty capture folder under root, named by the time and a random suffix."""
    capture = root / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    (capture / "views").mkdir(parents=True)
    return capture


def photo_stem(side: int | None) -> str:
    """Return a photo's file stem, which is also its View's ID: top, or the side photo's number."""
    return "top" if side is None else f"{side:02d}"


def photo_path(capture: Path, side: int | None) -> Path:
    """Return where a capture keeps the photo from above (side None) or a numbered side photo."""
    name = f"{photo_stem(side)}.jpg"
    return capture / name if side is None else capture / "views" / name


def save_capture(root: Path, top: bytes, sides: Sequence[bytes]) -> Path:
    """Write one Dish's photos under a new folder of root, and return the folder."""
    capture = new_capture(root)
    save_photo(top, photo_path(capture, None))
    for number, side in enumerate(sides, start=1):
        save_photo(side, photo_path(capture, number))
    return capture
