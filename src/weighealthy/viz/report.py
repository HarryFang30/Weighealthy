"""Write a Dish's Estimate for a person: the overlay, a JSON file, and what to doubt in it."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from weighealthy.domain import Dish, ViewKind
from weighealthy.pipeline.pipeline import PipelineResult
from weighealthy.recognition.vocabulary import UNKNOWN
from weighealthy.viz.overlay import render_breakdown

BREAKDOWN_FILE = "breakdown.png"
ESTIMATE_FILE = "estimate.json"


def save_report(dish: Dish, result: PipelineResult, output: Path) -> None:
    """Write breakdown.png, each food outlined on the Top-down View, and estimate.json."""
    view = next((v for v in dish.views if v.kind is ViewKind.TOP_DOWN), dish.views[0])
    output.mkdir(parents=True, exist_ok=True)
    render_breakdown(view.path, result.masks[view.id].foods, result.estimate).save(
        output / BREAKDOWN_FILE
    )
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
