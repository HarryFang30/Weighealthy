"""Scale from a model's own metric output, with an optional calibrated correction."""

from __future__ import annotations

from collections.abc import Mapping

from weighealthy.domain import Reconstruction, ViewMasks
from weighealthy.scale.base import ScaleError


class ModelMetricAnchor:
    def __init__(self, correction: float = 1.0) -> None:
        self._correction = correction

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        if not reconstruction.is_metric:
            raise ScaleError("This Reconstruction model does not output metric scale.")
        return self._correction
