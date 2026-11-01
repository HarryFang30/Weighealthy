"""Compare reconstruction models on real Dishes against the overhead depth sensor.

Each model reconstructs a View Set that includes the Top-down View. Its depth for that View is
aligned to the sensor by one scale factor and then compared, focusing on height above the Vessel,
which is what Food Volume depends on. The same run records whether the Rig gives a stable scale.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit, ViewSetSpec
from weighealthy.domain import ReconstructedView, Reconstruction
from weighealthy.reconstruction import build_reconstructor
from weighealthy.reconstruction.geometry import resample_to_view

SENSOR_UNITS_PER_METER = 10_000
MAX_SENSOR_DEPTH_M = 0.6
BACKGROUND_MARGIN_M = 0.02
FOOD_MIN_HEIGHT_M = 0.005
PLANE_TOLERANCE_M = 0.003
PLANE_ITERATIONS = 300
BORDER_FRACTION = 0.08
# From the Nutrition5k paper: 5.957e-3 cm^2 per pixel at 35.9 cm, for 640 by 480 images.
SENSOR_FOCAL_PX = 35.9 / np.sqrt(5.957e-3)


@dataclass(frozen=True)
class Candidate:
    name: str
    model: str


def load_sensor_depth(path: Path) -> np.ndarray:
    """Read overhead depth in meters, with 0 where the sensor has no reading."""
    depth = np.asarray(Image.open(path), dtype=np.float32) / SENSOR_UNITS_PER_METER
    depth[depth > MAX_SENSOR_DEPTH_M] = 0
    return depth


def dish_region(sensor: np.ndarray) -> np.ndarray:
    """Pixels nearer than the background, which covers the Vessel and the food."""
    valid = sensor > 0
    return valid & (sensor < np.percentile(sensor[valid], 95) - BACKGROUND_MARGIN_M)


def fit_depth_plane(depth: np.ndarray, region: np.ndarray, seed: int = 0) -> np.ndarray:
    """RANSAC a plane z = a*u + b*v + c through the region and evaluate it over the image."""
    rows, columns = np.nonzero(region)
    values = depth[rows, columns]
    design = np.stack([columns, rows, np.ones_like(rows)], axis=1, dtype=np.float64)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(values), dtype=bool)
    for _ in range(PLANE_ITERATIONS):
        sample = rng.choice(len(values), 3, replace=False)
        try:
            coefficients = np.linalg.solve(design[sample], values[sample])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(design @ coefficients - values) < PLANE_TOLERANCE_M
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    coefficients, *_ = np.linalg.lstsq(design[best_inliers], values[best_inliers], rcond=None)
    all_rows, all_columns = np.indices(depth.shape)
    return coefficients[0] * all_columns + coefficients[1] * all_rows + coefficients[2]


def compare_depth(
    predicted: np.ndarray, sensor: np.ndarray, predicted_focal: float, sensor_focal: float
) -> dict[str, float]:
    """Score predicted depth against the sensor after aligning scale over the dish region.

    Volume sums height times each pixel's footprint under each camera's own focal length, over
    every pixel either depth map places above the Vessel, so focal errors and misplaced food count.
    """
    region = dish_region(sensor) & (predicted > 0)
    scale = float(np.median(sensor[region] / predicted[region]))
    aligned = predicted * scale

    sensor_height = fit_depth_plane(sensor, region) - sensor
    predicted_height = fit_depth_plane(aligned, region) - aligned
    food = region & (sensor_height > FOOD_MIN_HEIGHT_M)
    either = region & (food | (predicted_height > FOOD_MIN_HEIGHT_M))

    sensor_area = (sensor / sensor_focal) ** 2
    predicted_area = (aligned / predicted_focal) ** 2
    sensor_volume = float((np.maximum(sensor_height, 0) * sensor_area)[either].sum())
    predicted_volume = float((np.maximum(predicted_height, 0) * predicted_area)[either].sum())

    has_food = food.any() and sensor_volume > 0
    return {
        "scale": scale,
        "depth_mae_mm": float(np.abs(aligned - sensor)[region].mean() * 1000),
        "abs_rel": float((np.abs(aligned - sensor)[region] / sensor[region]).mean()),
        "height_mae_mm": (
            float(np.abs(predicted_height - sensor_height)[food].mean() * 1000)
            if has_food
            else np.nan
        ),
        "volume_ratio": predicted_volume / sensor_volume if has_food else np.nan,
        "volume_error_pct": (
            abs(predicted_volume - sensor_volume) / sensor_volume * 100 if has_food else np.nan
        ),
    }


def view_focal_length(view: ReconstructedView) -> float:
    """Recover a View's focal length in depth-map pixels from its points and pose."""
    height, width = view.depth.shape
    columns = np.arange(width) - width / 2
    camera = (view.points - view.world_from_camera[:3, 3]) @ view.world_from_camera[:3, :3]
    off_axis = np.abs(columns) > width / 4
    ratios = columns[off_axis] * camera[:, off_axis, 2] / camera[:, off_axis, 0]
    return float(np.nanmedian(ratios))


def rig_scale_terms(
    reconstruction: Reconstruction, top_view_id: str, scale: float, sensor: np.ndarray
) -> dict[str, float]:
    """Measure Rig quantities in meters to see how stable each is across Dishes."""
    top = reconstruction.view(top_view_id)
    width = top.depth.shape[1]
    strip = max(1, int(BORDER_FRACTION * width))
    border_columns = np.r_[0:strip, width - strip : width]
    sensor_border = sensor[:, border_columns]
    terms = {
        "border_depth_m": float(np.median(top.depth[:, border_columns])) * scale,
        "sensor_border_depth_m": float(np.median(sensor_border[sensor_border > 0])),
    }
    side_centers = [
        view.world_from_camera[:3, 3]
        for view in reconstruction.views
        if view.view_id != top_view_id
    ]
    if side_centers:
        centroid = np.mean(side_centers, axis=0)
        radius = np.linalg.norm(np.stack(side_centers) - centroid, axis=1).mean()
        top_distance = np.linalg.norm(top.world_from_camera[:3, 3] - centroid)
        terms["rig_radius_m"] = float(radius) * scale
        terms["top_camera_distance_m"] = float(top_distance) * scale
    return terms


def benchmark_dishes(
    dataset: Nutrition5k, split: OfficialSplit, count: int, seed: int
) -> list[str]:
    complete = [dish_id for dish_id in dataset.split(split) if dataset.is_complete(dish_id)]
    return random.Random(seed).sample(complete, min(count, len(complete)))


def run_benchmark(
    dataset: Nutrition5k,
    dish_ids: Iterable[str],
    candidates: Iterable[Candidate],
    side_counts: Iterable[int],
    views_root: Path,
    device: str = "cuda",
) -> pd.DataFrame:
    """Run every candidate on every Dish, for each number of Side Views (0 is Top-down only)."""
    import torch

    dish_ids = list(dish_ids)
    side_counts = list(side_counts)
    rows = []
    for candidate in candidates:
        reconstructor = build_reconstructor(candidate.name, candidate.model, device)
        for side_count in side_counts:
            for dish_id in dish_ids:
                dish = dataset.dish(dish_id, ViewSetSpec(True, side_count), views_root)
                sensor_full = load_sensor_depth(dataset.top_down_depth(dish_id))
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                reconstruction = reconstructor.reconstruct(dish.views)
                seconds = time.perf_counter() - start

                top = reconstruction.view("top")
                sensor = resample_to_view(sensor_full, top)
                map_width = top.depth.shape[1]
                crop_width = top.crop_box[2] - top.crop_box[0]
                focal = view_focal_length(top)
                metrics = compare_depth(
                    top.depth, sensor, focal, SENSOR_FOCAL_PX * map_width / crop_width
                )
                rows.append(
                    {
                        "model": candidate.name,
                        "side_views": side_count,
                        "dish_id": dish_id,
                        "top_focal_px": focal * crop_width / map_width,
                        **metrics,
                        **rig_scale_terms(reconstruction, "top", metrics["scale"], sensor),
                        "seconds": seconds,
                        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                    }
                )
        del reconstructor
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Median of each metric per configuration, plus the spread of the Rig quantities."""
    metrics = [
        "height_mae_mm",
        "volume_error_pct",
        "volume_ratio",
        "depth_mae_mm",
        "abs_rel",
        "scale",
        "top_focal_px",
    ]
    timing = ["seconds", "peak_gpu_gb"]
    grouped = results.groupby(["model", "side_views"])
    summary = grouped[metrics + timing].median()
    for column in ("rig_radius_m", "top_camera_distance_m", "border_depth_m"):
        if column in results:
            summary[f"{column}_median"] = grouped[column].median()
            summary[f"{column}_spread_pct"] = grouped[column].apply(_relative_spread)
    return summary.sort_values("height_mae_mm")


def parse_candidates(
    specs: Iterable[str], aliases: Mapping[str, str] | None = None
) -> list[Candidate]:
    """Parse name=model command line entries."""
    candidates = []
    for spec in specs:
        name, model = spec.split("=", 1)
        candidates.append(Candidate(name, (aliases or {}).get(model, model)))
    return candidates


def _relative_spread(values: pd.Series) -> float:
    """Half the interquartile range as a percentage of the median."""
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return float((q3 - q1) / 2 / median * 100)
