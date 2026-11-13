"""The Food Table: density and nutrition per gram for every Vocabulary entry.

Energy and macronutrients come from the Nutrition5k ingredient table. Literature Density comes
from the FAO/INFOODS Density Database v2.0, assigned by food group.

Sensor densities are Effective Density fitted on the Food Volumes that Nutrition5k's overhead
depth sensor gives on the fit Dishes. An entry with fewer than three Dishes dominated by it takes
its food group's median, and one whose group has no measured entry keeps Literature Density. A
setup that measures true Food Volume, such as an MCard capture, can use them without a
calibration of its own; see docs/adr/0007 and docs/adr/0012. `sensor_densities.json` is the
output of:

    weighealthy calibrate --run-dir runs/nutrition5k/sensor_depth_fit --densities-only \\
        --output src/weighealthy/resources/sensor_densities.json
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from statistics import median
from typing import Literal

import yaml

from weighealthy.domain import UNKNOWN

DensitySource = Literal["literature", "sensor"]


@dataclass(frozen=True)
class FoodRecord:
    name: str
    group: str
    density_g_per_ml: float
    energy_kcal_per_g: float
    fat_g_per_g: float
    carb_g_per_g: float
    protein_g_per_g: float

    def amounts(self, mass_g: float) -> dict[str, float]:
        """The totals of this many grams of the food, keyed as domain.TOTAL_FIELDS."""
        return {
            "mass_g": mass_g,
            "energy_kcal": mass_g * self.energy_kcal_per_g,
            "fat_g": mass_g * self.fat_g_per_g,
            "carb_g": mass_g * self.carb_g_per_g,
            "protein_g": mass_g * self.protein_g_per_g,
        }


class FoodTable:
    def __init__(self, records: Iterable[FoodRecord]) -> None:
        self._records = {record.name: record for record in records}
        self._unknown = _typical_record(self._records.values())

    @classmethod
    def load(cls, densities: DensitySource = "literature") -> FoodTable:
        """Load the packaged Food Table with Literature Density or the sensor densities."""
        package = resources.files("weighealthy.resources")
        groups = yaml.safe_load((package / "food_groups.yaml").read_text())
        group_of = {food: name for name, group in groups.items() for food in group["foods"]}

        records = []
        with (package / "food_nutrition.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                group = group_of[row["name"]]
                records.append(
                    FoodRecord(
                        name=row["name"],
                        group=group,
                        density_g_per_ml=groups[group]["density"],
                        energy_kcal_per_g=float(row["energy_kcal_per_g"]),
                        fat_g_per_g=float(row["fat_g_per_g"]),
                        carb_g_per_g=float(row["carb_g_per_g"]),
                        protein_g_per_g=float(row["protein_g_per_g"]),
                    )
                )
        table = cls(records)
        if densities == "sensor":
            fitted = json.loads((package / "sensor_densities.json").read_text())["densities"]
            table = table.with_densities(fitted)
        return table

    @property
    def names(self) -> list[str]:
        return list(self._records)

    def record(self, entry: str) -> FoodRecord:
        """Look up an entry; anything outside the Vocabulary gets typical values."""
        return self._records.get(entry, self._unknown)

    def with_densities(self, densities: Mapping[str, float]) -> FoodTable:
        """Return a copy that uses the given densities, such as Effective Density."""
        return FoodTable(
            replace(record, density_g_per_ml=densities.get(record.name, record.density_g_per_ml))
            for record in self._records.values()
        )


def read_densities(path: Path) -> dict[str, float]:
    """Read the densities in a file that `fit-densities` or `calibrate` wrote."""
    densities = json.loads(Path(path).read_text())["densities"]
    return {entry: float(density) for entry, density in densities.items()}


def _typical_record(records: Iterable[FoodRecord]) -> FoodRecord:
    records = list(records)
    return FoodRecord(
        name=UNKNOWN,
        group=UNKNOWN,
        density_g_per_ml=median(r.density_g_per_ml for r in records),
        energy_kcal_per_g=median(r.energy_kcal_per_g for r in records),
        fat_g_per_g=median(r.fat_g_per_g for r in records),
        carb_g_per_g=median(r.carb_g_per_g for r in records),
        protein_g_per_g=median(r.protein_g_per_g for r in records),
    )
