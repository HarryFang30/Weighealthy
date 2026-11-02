"""The interface every reconstruction model implements."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from weighealthy.domain import Reconstruction, View


class Reconstructor(Protocol):
    def reconstruct(self, views: Sequence[View]) -> Reconstruction:
        """Recover camera poses and per-View geometry from a View Set."""
        ...
