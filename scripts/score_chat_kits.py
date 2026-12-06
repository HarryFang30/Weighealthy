"""Score a chat model's answers in the kits that scripts/build_chat_kits.py builds.

    python scripts/score_chat_kits.py runs/chat_kits --service chatgpt

OmniFood8K: one factor each for mass and energy, fitted by least absolute deviation on the
calibration samples, as `weighealthy fit-factor` does for the pipeline, then applied to the
evaluation samples. Phone captures: the test plates as answered. Error % is the mean absolute
error over the mean true value; a missing answer counts as an Estimate of zero.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from weighealthy.experiments.calibration import lad_factor

FIELDS = ("mass_g", "energy_kcal")


def read_rows(path: Path) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def load(kit: Path, service: str) -> tuple[dict[str, dict], dict[str, tuple[float, float]]]:
    labels = {row["dish_id"]: row for row in read_rows(kit / "labels.csv")}
    answers = {
        row["dish_id"]: (float(row["mass_g"]), float(row["energy_kcal"]))
        for row in read_rows(kit / "results.csv")
        if row["service"] == service and row["mode"] == "multi" and row["mass_g"]
    }
    return labels, answers


def report(title: str, ids: list[str], labels, answers, factors=(1.0, 1.0)) -> None:
    missing = sum(dish_id not in answers for dish_id in ids)
    print(f"{title}: {len(ids)} dishes, {missing} without an answer")
    for k, (field, unit) in enumerate(zip(FIELDS, ("g", "kcal"), strict=True)):
        truth = np.array([float(labels[dish_id][field]) for dish_id in ids])
        guess = np.array([answers[d][k] * factors[k] if d in answers else 0.0 for d in ids])
        mae = np.abs(guess - truth).mean()
        bias = (guess - truth).mean()
        print(
            f"  {field:12s} MAE {mae:6.1f} {unit:4s} = {100 * mae / truth.mean():5.1f}%   "
            f"bias {bias:+6.1f} {unit}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kits", type=Path)
    parser.add_argument("--service", default="chatgpt")
    args = parser.parse_args()

    labels, answers = load(args.kits / "omnifood8k", args.service)
    fit = [d for d, row in labels.items() if row["set"] == "calibration" and d in answers]
    scored = [d for d, row in labels.items() if row["set"] == "evaluation"]
    factors = tuple(
        lad_factor([answers[d][k] for d in fit], [float(labels[d][field]) for d in fit])
        for k, field in enumerate(FIELDS)
    )
    print(
        f"OmniFood8K factors on {len(fit)} samples: mass {factors[0]:.3f}, energy {factors[1]:.3f}"
    )
    report("OmniFood8K, nothing fitted", scored, labels, answers)
    report("OmniFood8K, one factor per total", scored, labels, answers, factors)

    labels, answers = load(args.kits / "phone", args.service)
    report("Phone captures", list(labels), labels, answers)


if __name__ == "__main__":
    main()
