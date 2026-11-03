"""Fix the absolute scale of a Reconstruction from a Scale Anchor."""

from __future__ import annotations

from weighealthy.scale.base import ScaleAnchor, ScaleError
from weighealthy.scale.card import CardAnchor
from weighealthy.scale.fallback import FallbackAnchor
from weighealthy.scale.height import CameraHeightAnchor
from weighealthy.scale.metric import ModelMetricAnchor
from weighealthy.scale.rig import RigAnchor

__all__ = [
    "CameraHeightAnchor",
    "CardAnchor",
    "FallbackAnchor",
    "ModelMetricAnchor",
    "RigAnchor",
    "ScaleAnchor",
    "ScaleError",
]
