"""Scale from the fixed Nutrition5k Rig, calibrated once against the depth sensor.

Reconstruction models normalize their output by the scene's size. The Rig keeps that size nearly
the same for every Dish, so one factor per model and View Set converts their units to meters. The
factor is measured on training Dishes by `weighealthy benchmark reconstruction`.
"""

from __future__ import annotations

from collections.abc import Mapping

from weighealthy.domain import Reconstruction, ViewMasks


class RigAnchor:
    def __init__(self, meters_per_unit: float) -> None:
        self._meters_per_unit = meters_per_unit

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        return self._meters_per_unit
