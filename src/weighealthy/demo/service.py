"""Estimate uploaded photos on one loaded pipeline, a Dish at a time."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from weighealthy.data.captures import load_capture
from weighealthy.demo.capture import (
    CAPTURE_ID_PATTERN,
    new_capture,
    photo_path,
    photo_stem,
    save_capture,
    save_photo,
)
from weighealthy.demo.live import (
    CHECK_SIDE_PX,
    TOP_CHECK_SIDE_PX,
    LiveCapture,
    ViewCheck,
    check_path,
    check_view,
    render_check,
    side_number,
)
from weighealthy.domain import Dish, DishError, ViewKind
from weighealthy.pipeline import Pipeline, PipelineConfig, PipelineResult
from weighealthy.recognition.given import GivenFoods
from weighealthy.viz.overlay import marker_centers
from weighealthy.viz.report import WEB_BREAKDOWN_FILE, estimate_notes, overlay_view, save_report

OVERLAY_SIDE_PX = 1600
# Live captures whose Food Masks are kept in memory, a few Dishes' worth; older ones are dropped.
LIVE_CAPTURES_KEPT = 4
WARM_UP_FOOD = "food"


@dataclass(frozen=True)
class DemoEstimate:
    capture_id: str
    result: PipelineResult
    notes: tuple[str, ...]
    seconds: float
    # Where each food's marker goes on the overlay's View, as shares of its width and height.
    markers: dict[str, tuple[float, float]]


class NoLiveCapture(KeyError):
    """A live capture ID that names no capture still open."""


class DemoService:
    """Keeps the uploaded captures under root, each with its overlay and estimate.json."""

    def __init__(
        self, pipeline: Pipeline, config: PipelineConfig, root: Path, recognizes: bool = True
    ) -> None:
        self._pipeline = pipeline
        self._views = config.views.spec()
        self._root = Path(root)
        self.config_name = config.name
        self.recognizes = recognizes
        self.takes_side_photos = self._views.side_count != 0
        # A photo's EXIF focal length is only read when the Reconstruction is stretched to it.
        self.reads_focal_length = config.reconstructor.known_focal_length
        # The models hold one Dish at a time, whatever the web server runs at once.
        self._models = threading.Lock()
        self._live: OrderedDict[str, LiveCapture] = OrderedDict()
        self._live_lock = threading.Lock()

    def estimate(
        self, top: bytes, sides: Sequence[bytes], food_names: Sequence[str] = ()
    ) -> DemoEstimate:
        """Store the photos as a capture and estimate it, naming the foods if any are given."""
        started = time.perf_counter()
        capture = save_capture(self._root, top, sides)
        dish = load_capture(capture, self._views)
        names = [name for name in food_names if name.strip()]
        pipeline = self._pipeline.with_foods(names) if names else self._pipeline
        with self._models:
            result = pipeline.run(dish)
        return self._report(capture, dish, result, started)

    def warm_up(self, capture: Path) -> float:
        """Run the models once on a capture folder, so the first Dish on stage is not the slowest.

        The foods are given one generic name, since only the time counts. Returns the seconds.
        """
        started = time.perf_counter()
        dish = load_capture(capture, self._views)
        with self._models, contextlib.suppress(DishError):
            self._pipeline.with_foods([WARM_UP_FOOD]).run(dish)
        return time.perf_counter() - started

    def start_live(self, food_names: Sequence[str]) -> tuple[str, tuple[str, ...]]:
        """Open a live capture for these foods. Returns its ID and the names as cleaned."""
        try:
            names = tuple(GivenFoods(food_names).names)
        except ValueError as error:
            raise DishError("Name the foods before taking the photos.") from error
        capture = new_capture(self._root)
        with self._live_lock:
            self._live[capture.name] = LiveCapture(capture, names)
            while len(self._live) > LIVE_CAPTURES_KEPT:
                self._live.popitem(last=False)
        return capture.name, names

    def add_live_photo(self, capture_id: str, slot: str, photo: bytes) -> ViewCheck:
        """Store a live capture's photo in its slot, replacing any earlier one, and segment it."""
        live = self._live_capture(capture_id)
        side = side_number(slot)
        if side is not None and not self.takes_side_photos:
            raise DishError("This configuration measures the photo from above alone.")
        path = photo_path(live.folder, side)
        save_photo(photo, path)
        view = next(view for view in self._dish(live).views if view.path == path)
        started = time.perf_counter()
        with self._models:
            masks = self._pipeline.segment_view(view, live.food_names)
        seconds = time.perf_counter() - started
        live.masks[view.id] = masks
        # The page shows the photo from above's check as the result, so it is drawn larger.
        size = CHECK_SIDE_PX if side is not None else TOP_CHECK_SIDE_PX
        render_check(path, masks, live.food_names, check_path(live.folder, view.id), size)
        return check_view(view.id, masks, live.food_names, seconds)

    def measure_live(self, capture_id: str) -> DemoEstimate:
        """Estimate a live capture from its photos so far, segmenting only those not yet done."""
        started = time.perf_counter()
        live = self._live_capture(capture_id)
        dish = self._dish(live)
        if not any(view.kind is ViewKind.TOP_DOWN for view in dish.views):
            raise DishError("Take the photo from above first.")
        segmented = {view.id: live.masks[view.id] for view in dish.views if view.id in live.masks}
        with self._models:
            result = self._pipeline.with_foods(live.food_names).run(dish, segmented)
        # The page draws the result from the photo's check, so the overlay is kept afterwards.
        return self._report(live.folder, dish, result, started, wait=False)

    def live_check(self, capture_id: str, slot: str) -> Path | None:
        """Return the drawn check of a live capture's photo, or None if there is none."""
        if not re.fullmatch(CAPTURE_ID_PATTERN, capture_id):
            return None
        try:
            side = side_number(slot)
        except ValueError:
            return None
        path = check_path(self._root / capture_id, photo_stem(side))
        return path if path.is_file() else None

    def breakdown(self, capture_id: str) -> Path | None:
        """Return a capture's overlay, or None when the ID names no finished capture."""
        if not re.fullmatch(CAPTURE_ID_PATTERN, capture_id):
            return None
        path = self._root / capture_id / WEB_BREAKDOWN_FILE
        return path if path.is_file() else None

    def _live_capture(self, capture_id: str) -> LiveCapture:
        with self._live_lock:
            live = self._live.get(capture_id)
        if live is None:
            raise NoLiveCapture(capture_id)
        return live

    def _dish(self, live: LiveCapture) -> Dish:
        return load_capture(live.folder, self._views)

    def _report(
        self, capture: Path, dish: Dish, result: PipelineResult, started: float, wait: bool = True
    ) -> DemoEstimate:
        """Keep the overlay and estimate.json with the capture, before answering or, if not
        waited for, alongside."""
        if wait:
            save_report(dish, result, capture, web_side_px=OVERLAY_SIDE_PX)
        else:
            threading.Thread(
                target=save_report,
                args=(dish, result, capture),
                kwargs={"web_side_px": OVERLAY_SIDE_PX},
                daemon=True,
            ).start()
        view = overlay_view(dish)
        food_masks = result.masks[view.id].foods
        markers = {}
        for name, (x, y) in marker_centers(food_masks).items():
            height, width = food_masks[name].shape
            markers[name] = (x / width, y / height)
        return DemoEstimate(
            capture_id=capture.name,
            result=result,
            notes=tuple(estimate_notes(result)),
            seconds=time.perf_counter() - started,
            markers=markers,
        )
