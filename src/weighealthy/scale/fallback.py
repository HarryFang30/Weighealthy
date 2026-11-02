"""Use a second Scale Anchor when the first cannot measure the Dish."""

from __future__ import annotations

from collections.abc import Mapping

from weighealthy.domain import Reconstruction, ViewMasks
from weighealthy.scale.base import ScaleAnchor, ScaleError


class FallbackAnchor:
    def __init__(self, primary: ScaleAnchor, fallback: ScaleAnchor) -> None:
        self._primary = primary
        self._fallback = fallback

    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        try:
            return self._primary.meters_per_unit(reconstruction, masks)
        except ScaleError as primary_error:
            try:
                return self._fallback.meters_per_unit(reconstruction, masks)
            except ScaleError as fallback_error:
                raise ScaleError(f"{primary_error} {fallback_error}") from fallback_error
