"""The demo service's web face: the pages and the requests they make. See docs/demo.md.

GET  /                                  the page
GET  /stage                             the page for presenting live, on a projector
GET  /info                              what the service takes, and the Vocabulary
POST /estimate                          multipart form: top (one photo), sides (photos), foods
                                        (names, optional)
GET  /captures/{capture_id}/breakdown.jpg   a finished capture's overlay

A live capture takes its photos one at a time, each segmented as it arrives:

POST /live                              form: foods (names); opens a live capture
POST /live/{capture_id}/photos/{slot}   multipart form: photo; slot is top or a side number
GET  /live/{capture_id}/photos/{slot}/check.jpg   that photo with its foods and card drawn
POST /live/{capture_id}/measure         estimates the Dish from its photos so far
"""

from __future__ import annotations

import re
from http import HTTPStatus
from importlib import resources
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from weighealthy.demo.capture import MAX_SIDE_PX
from weighealthy.demo.live import ViewCheck
from weighealthy.demo.service import DemoEstimate, DemoService, NoLiveCapture
from weighealthy.domain import UNKNOWN, DishError
from weighealthy.estimation.food_table import FoodTable
from weighealthy.viz.overlay import Color, food_colors, marker_ink, name_colors

MAX_SIDE_VIEWS = 16
MAX_PHOTO_MB = 64
MAX_PHOTO_BYTES = MAX_PHOTO_MB * 1024 * 1024


def _hex(color: Color) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def _names(foods: str) -> list[str]:
    return re.split(r"[,\n]", foods)


def _read(upload: UploadFile) -> bytes:
    photo = upload.file.read(MAX_PHOTO_BYTES + 1)
    if len(photo) > MAX_PHOTO_BYTES:
        raise HTTPException(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"A photo is larger than {MAX_PHOTO_MB} MB."
        )
    return photo


def _refused(error: DishError) -> HTTPException:
    return HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, f"Could not estimate this Dish: {error}")


def _no_live_capture() -> HTTPException:
    return HTTPException(HTTPStatus.NOT_FOUND, "No such live capture: open a new one.")


def _answer(found: DemoEstimate) -> dict:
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
                # Where the marker sits, as shares of the overlay's width and height.
                "at": found.markers.get(food.label.name),
            }
            for food in estimate.foods
        ],
        "notes": list(found.notes),
        "seconds": found.seconds,
        "breakdown": f"/captures/{found.capture_id}/breakdown.jpg",
    }


def _check_answer(capture_id: str, slot: str, check: ViewCheck) -> dict:
    colors = name_colors(check.food_shares)
    return {
        "slot": slot,
        "view": check.view_id,
        "card": check.card,
        "foods": [
            {"name": name, "share": share, "color": _hex(colors[name])}
            for name, share in check.food_shares.items()
        ],
        "seconds": check.seconds,
        "check": f"/live/{capture_id}/photos/{slot}/check.jpg",
    }


def create_app(service: DemoService) -> FastAPI:
    app = FastAPI(title="Weighealthy", docs_url=None, redoc_url=None)
    pages = resources.files("weighealthy.resources")
    page = pages.joinpath("demo_page.html").read_text()
    stage = pages.joinpath("stage_page.html").read_text()
    vocabulary = [name for name in FoodTable.load().names if name != UNKNOWN]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/stage", response_class=HTMLResponse)
    def stage_page() -> str:
        return stage

    @app.get("/info")
    def info() -> dict:
        return {
            "config": service.config_name,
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
            raise HTTPException(
                HTTPStatus.UNPROCESSABLE_ENTITY, f"Send at most {MAX_SIDE_VIEWS} side photos."
            )
        photos = [_read(upload) for upload in (top, *sides)]
        try:
            found = service.estimate(photos[0], photos[1:], _names(foods))
        except DishError as error:
            raise _refused(error) from error
        return _answer(found)

    @app.post("/live")
    def start_live(foods: Annotated[str, Form()] = "") -> dict:
        try:
            capture_id, names = service.start_live(_names(foods))
        except DishError as error:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
        colors = name_colors(names)
        return {
            "capture_id": capture_id,
            "foods": [{"name": name, "color": _hex(colors[name])} for name in names],
        }

    @app.post("/live/{capture_id}/photos/{slot}")
    def add_live_photo(capture_id: str, slot: str, photo: Annotated[UploadFile, File()]) -> dict:
        try:
            check = service.add_live_photo(capture_id, slot, _read(photo))
        except NoLiveCapture as error:
            raise _no_live_capture() from error
        except ValueError as error:
            raise HTTPException(HTTPStatus.NOT_FOUND, str(error)) from error
        except DishError as error:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(error)) from error
        return _check_answer(capture_id, slot, check)

    @app.get("/live/{capture_id}/photos/{slot}/check.jpg")
    def live_check(capture_id: str, slot: str) -> FileResponse:
        path = service.live_check(capture_id, slot)
        if path is None:
            raise HTTPException(HTTPStatus.NOT_FOUND, "No such photo.")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/live/{capture_id}/measure")
    def measure_live(capture_id: str) -> dict:
        try:
            found = service.measure_live(capture_id)
        except NoLiveCapture as error:
            raise _no_live_capture() from error
        except DishError as error:
            raise _refused(error) from error
        return _answer(found)

    @app.get("/captures/{capture_id}/breakdown.jpg")
    def breakdown(capture_id: str) -> FileResponse:
        path = service.breakdown(capture_id)
        if path is None:
            raise HTTPException(HTTPStatus.NOT_FOUND, "No such capture.")
        return FileResponse(path, media_type="image/jpeg")

    return app
