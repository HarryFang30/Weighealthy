"""The interface every Scale Anchor implements."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from weighealthy.domain import DishError, Reconstruction, ViewMasks


class ScaleError(DishError):
    """The Scale Anchor could not be measured in this Dish."""


class ScaleAnchor(Protocol):
    def meters_per_unit(
        self, reconstruction: Reconstruction, masks: Mapping[str, ViewMasks]
    ) -> float:
        """Return the factor that converts Reconstruction units to meters."""
        ...
