"""Estimate uploaded photos on one loaded pipeline, a Dish at a time."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from weighealthy.data.captures import load_capture
from weighealthy.demo.capture import CAPTURE_ID_PATTERN, save_capture
from weighealthy.pipeline import Pipeline, PipelineConfig, PipelineResult
from weighealthy.viz.report import WEB_BREAKDOWN_FILE, estimate_notes, save_report

OVERLAY_SIDE_PX = 1600


@dataclass(frozen=True)
class DemoEstimate:
    capture_id: str
    result: PipelineResult
    notes: tuple[str, ...]
    seconds: float


class DemoService:
    """Keeps the uploaded captures under root, each with its overlay and estimate.json."""

    def __init__(
        self, pipeline: Pipeline, config: PipelineConfig, root: Path, recognizes: bool = True
    ) -> None:
        self._pipeline = pipeline
        self._views = config.views
        self._root = Path(root)
        self.recognizes = recognizes
        self.takes_side_photos = config.views.side_count != 0
        # A photo's EXIF focal length is only read when the Reconstruction is stretched to it.
        self.reads_focal_length = config.reconstructor.known_focal_length
        # The models hold one Dish at a time, whatever the web server runs at once.
        self._models = threading.Lock()

    def estimate(
        self, top: bytes, sides: Sequence[bytes], food_names: Sequence[str] = ()
    ) -> DemoEstimate:
        """Store the photos as a capture and estimate it, naming the foods if any are given."""
        started = time.perf_counter()
        capture = save_capture(self._root, top, sides)
        dish = load_capture(
            capture,
            include_top_down=self._views.top_down,
            include_side=self._views.side_count != 0,
        )
        names = [name for name in food_names if name.strip()]
        pipeline = self._pipeline.with_foods(names) if names else self._pipeline
        with self._models:
            result = pipeline.run(dish)
        save_report(dish, result, capture, web_side_px=OVERLAY_SIDE_PX)
        return DemoEstimate(
            capture_id=capture.name,
            result=result,
            notes=tuple(estimate_notes(result)),
            seconds=time.perf_counter() - started,
        )

    def breakdown(self, capture_id: str) -> Path | None:
        """Return a capture's overlay, or None when the ID names no finished capture."""
        if not re.fullmatch(CAPTURE_ID_PATTERN, capture_id):
            return None
        path = self._root / capture_id / WEB_BREAKDOWN_FILE
        return path if path.is_file() else None
