"""Write a Dish's Estimate for a person: the overlay, a JSON file, and what to doubt in it."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from weighealthy.domain import UNKNOWN, Dish, View, ViewKind
from weighealthy.pipeline.pipeline import PipelineResult
from weighealthy.viz.overlay import render_breakdown

BREAKDOWN_FILE = "breakdown.png"
WEB_BREAKDOWN_FILE = "breakdown.jpg"
ESTIMATE_FILE = "estimate.json"
WEB_QUALITY = 88


def save_report(
    dish: Dish, result: PipelineResult, output: Path, web_side_px: int | None = None
) -> Path:
    """Write the overlay, each food outlined on the Top-down View, and estimate.json.

    The overlay is breakdown.png at the photo's size, with a panel of each food's mass. Given
    web_side_px it is breakdown.jpg, no longer than that, which a web page loads many times
    faster, and without the panel, since the page lists the foods. Returns the overlay's path.
    """
    view = overlay_view(dish)
    output.mkdir(parents=True, exist_ok=True)
    overlay = render_breakdown(
        view.path, result.masks[view.id].foods, result.estimate, panel=web_side_px is None
    )
    if web_side_px is None:
        path = output / BREAKDOWN_FILE
        overlay.save(path)
    else:
        path = output / WEB_BREAKDOWN_FILE
        overlay = overlay.convert("RGB")
        overlay.thumbnail((web_side_px, web_side_px))
        overlay.save(path, quality=WEB_QUALITY)
    (output / ESTIMATE_FILE).write_text(
        json.dumps(
            {
                "mass_g": result.estimate.mass_g,
                "energy_kcal": result.estimate.energy_kcal,
                "foods": [asdict(food) for food in result.estimate.foods],
            },
            indent=2,
        )
    )
    return path


def overlay_view(dish: Dish) -> View:
    """Return the View the overlay is drawn on: the Top-down View, or else the first."""
    return next((v for v in dish.views if v.kind is ViewKind.TOP_DOWN), dish.views[0])


def estimate_notes(result: PipelineResult) -> list[str]:
    """Name the foods that got no volume, and those whose name took a typical density."""
    notes = []
    measured = {item.label.name for item in result.estimate.foods}
    if missing := [label.name for label in result.labels if label.name not in measured]:
        notes.append(f"No volume measured for: {', '.join(missing)}")
    if unmatched := [
        item.label.name for item in result.estimate.foods if item.label.vocabulary_entry == UNKNOWN
    ]:
        notes.append(f"No Vocabulary entry, so a typical density, for: {', '.join(unmatched)}")
    return notes
