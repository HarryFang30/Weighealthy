"""Reconstruct camera poses and per-View geometry from a View Set."""

from __future__ import annotations

from weighealthy.reconstruction.base import Reconstructor


def build_reconstructor(name: str, model: str, device: str = "cuda") -> Reconstructor:
    """Create a Reconstructor by name. Upstream packages are imported only when requested."""
    if name == "vggt":
        from weighealthy.reconstruction.vggt import VggtReconstructor

        return VggtReconstructor(model, device, head="depth")
    if name == "vggt_point":
        from weighealthy.reconstruction.vggt import VggtReconstructor

        return VggtReconstructor(model, device, head="point")
    if name == "vggt_omega":
        from weighealthy.reconstruction.vggt_omega import VggtOmegaReconstructor

        return VggtOmegaReconstructor(model, device)
    if name == "pi3x":
        from weighealthy.reconstruction.pi3x import Pi3xReconstructor

        return Pi3xReconstructor(model, device)
    if name == "da3":
        from weighealthy.reconstruction.depth_anything3 import DepthAnything3Reconstructor

        return DepthAnything3Reconstructor(model, device)
    if name == "sensor":
        from weighealthy.reconstruction.sensor import SensorDepthReconstructor

        return SensorDepthReconstructor()
    raise ValueError(f"Unknown reconstructor: {name}")
