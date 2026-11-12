"""The demo service's web face: one page, one request that estimates, one that shows the overlay.

POST /estimate   multipart form: top (one photo), sides (photos), foods (names, optional)
"""

from __future__ import annotations

import re
from importlib import resources
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from weighealthy.demo.capture import MAX_SIDE_PX
from weighealthy.demo.service import DemoService
from weighealthy.domain import DishError
from weighealthy.estimation.food_table import FoodTable
from weighealthy.recognition.vocabulary import UNKNOWN
from weighealthy.viz.overlay import food_colors, marker_ink

MAX_SIDE_VIEWS = 16
MAX_PHOTO_BYTES = 64 * 1024 * 1024
UNREADABLE = 422
TOO_LARGE = 413


def _hex(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def create_app(service: DemoService) -> FastAPI:
    app = FastAPI(title="Weighealthy", docs_url=None, redoc_url=None)
    page = resources.files("weighealthy.resources").joinpath("demo_page.html").read_text()
    vocabulary = [name for name in FoodTable.load().names if name != UNKNOWN]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/info")
    def info() -> dict:
        return {
            "recognizes": service.recognizes,
            "side_photos": service.takes_side_photos,
            "vocabulary": vocabulary,
            # The page may shrink photos before sending them, unless their EXIF is needed.
            "shrink_to_px": None if service.reads_focal_length else MAX_SIDE_PX,
        }

    @app.post("/estimate")
    def estimate(
        top: Annotated[UploadFile, File()],
        sides: Annotated[list[UploadFile] | None, File()] = None,
        foods: Annotated[str, Form()] = "",
    ) -> dict:
        sides = sides or []
        if len(sides) > MAX_SIDE_VIEWS:
            raise HTTPException(UNREADABLE, f"Send at most {MAX_SIDE_VIEWS} side photos.")
        photos = [upload.file.read(MAX_PHOTO_BYTES + 1) for upload in (top, *sides)]
        if any(len(photo) > MAX_PHOTO_BYTES for photo in photos):
            raise HTTPException(TOO_LARGE, "A photo is larger than 64 MB.")
        try:
            found = service.estimate(photos[0], photos[1:], re.split(r"[,\n]", foods))
        except DishError as error:
            raise HTTPException(UNREADABLE, f"Could not estimate this Dish: {error}") from error
        estimate = found.result.estimate
        colors = food_colors(estimate)
        return {
            "capture_id": found.capture_id,
            "mass_g": estimate.mass_g,
            "energy_kcal": estimate.energy_kcal,
            "foods": [
                {
                    "name": food.label.name,
                    "entry": food.label.vocabulary_entry,
                    "volume_ml": food.volume_ml,
                    "density_g_per_ml": food.mass_g / food.volume_ml,
                    "mass_g": food.mass_g,
                    "energy_kcal": food.energy_kcal,
                    # The overlay's marker for this food: its number is its place in this list.
                    "color": _hex(colors[food.label.name]),
                    "ink": _hex(marker_ink(colors[food.label.name])),
                }
                for food in estimate.foods
            ],
            "notes": list(found.notes),
            "seconds": found.seconds,
            "breakdown": f"/captures/{found.capture_id}/breakdown.jpg",
        }

    @app.get("/captures/{capture_id}/breakdown.jpg")
    def breakdown(capture_id: str) -> FileResponse:
        path = service.breakdown(capture_id)
        if path is None:
            raise HTTPException(404, "No such capture.")
        return FileResponse(path, media_type="image/jpeg")

    return app
