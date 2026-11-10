"""Would the table plane hold the Support Surface better than the Vessel's own floor?

    python scripts/table_support/study.py --geometry runs/capture_geometry --captures CAPTURES

Reads the geometry that save_geometry.py wrote for the Food_Calibration_Test captures and prints,
for each Dish:

1. how flat the reconstructed table is, and how high the card and the bare plate sit above it:
   the plate's floor 40 to 70 mm from its center, and its rim 100 to 110 mm out;
2. the mass with the Support Surface as shipped, with the same floor measured along the table's
   normal, and with the surface at fixed heights above the table.

Every point counts (confidence quantile 0.0) and mass uses the sensor densities. See docs/adr/0015.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from weighealthy.domain import ReconstructedView, Reconstruction, ViewMasks
from weighealthy.estimation.food_table import FoodTable
from weighealthy.estimation.points import collect_points
from weighealthy.estimation.support import (
    DishFrame,
    SupportSurface,
    fit_dish_frame,
    fit_support_surface,
    settle_under_food,
)
from weighealthy.estimation.volume import integrate_food_volumes
from weighealthy.recognition.vocabulary import Vocabulary

BOWLS = ("cal_04_cucumber_slices", "cal_06_cantaloupe_and_honeydew", "test_08_tofu_and_rice")
TABLE_TOLERANCE_M = 0.003
CLEARANCE_PIXELS = 6
FLOOR_RADIUS_M = 0.02
FLOOR_PERCENTILE = 5
FLOOR_BAND_MM = (40, 70)
RIM_BAND_MM = (100, 110)
RULES = ("as shipped", "floor, table's normal", "6 mm above table", "8 mm above table")


def load(path: Path) -> tuple[ReconstructedView, ViewMasks, np.ndarray]:
    data = np.load(path)
    height, width = data["confidence"].shape
    view = ReconstructedView(
        view_id="top",
        points=data["points"].astype(np.float64),
        depth=np.ones((height, width)),
        confidence=data["confidence"],
        world_from_camera=data["world_from_camera"],
        crop_box=(0, 0, width, height),
    )
    foods = dict(zip(data["food_names"].tolist(), data["food_masks"], strict=True))
    vessel, card = data["vessel"], data["card"]
    masks = ViewMasks(
        foods=foods, vessel=vessel if vessel.any() else None, card=card if card.any() else None
    )
    return view, masks, data["camera_centers"]


def table_frame(view: ReconstructedView, masks: ViewMasks, cameras: np.ndarray) -> DishFrame:
    """A frame whose z = 0 is the plane through the table around the Dish and the card."""
    taken = np.any(list(masks.foods.values()), axis=0)
    for mask in (masks.vessel, masks.card):
        if mask is not None:
            taken = taken | mask
    table = ~ndimage.binary_dilation(taken, iterations=CLEARANCE_PIXELS) & (view.confidence > 0)
    points = view.points[table]
    rng = np.random.default_rng(0)
    if len(points) > 40_000:
        points = points[rng.choice(len(points), 40_000, replace=False)]
    best = np.zeros(len(points), dtype=bool)
    for _ in range(400):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        inliers = np.abs((points - a) @ (normal / length)) < TABLE_TOLERANCE_M
        if inliers.sum() > best.sum():
            best = inliers
    origin = points[best].mean(axis=0)
    _, _, axes = np.linalg.svd(points[best] - origin, full_matrices=False)
    if (cameras.mean(axis=0) - origin) @ axes[2] < 0:
        axes = np.stack([axes[0], -axes[1], -axes[2]])
    return DishFrame(origin=origin, axes=axes)


def flat(height: float) -> SupportSurface:
    return SupportSurface(np.r_[height, np.zeros(5)], height, height)


def floor_beside_food(support: np.ndarray, foods: list[np.ndarray]) -> float:
    """The Vessel's lowest points within a few centimeters of the food, as the pipeline finds."""
    food = np.concatenate([points[:, :2] for points in foods if len(points)])
    tree = cKDTree(food[:: max(1, len(food) // 20_000)])
    distance, _ = tree.query(support[:, :2], distance_upper_bound=FLOOR_RADIUS_M)
    beside = support[np.isfinite(distance), 2]
    return float(np.percentile(beside, FLOOR_PERCENTILE)) if len(beside) >= 50 else 0.0


def volumes(view, masks, cameras, rule: str) -> dict[str, float]:
    points = collect_points(Reconstruction(views=(view,)), {"top": masks}, 1.0, 0.0, ["top"])
    if rule == "as shipped":
        frame = fit_dish_frame(points.support, cameras)
        foods = {name: frame.to_local(found) for name, found in points.foods.items()}
        surface = settle_under_food(
            fit_support_surface(frame.to_local(points.support), foods.values()), foods.values()
        )
    else:
        frame = table_frame(view, masks, cameras)
        foods = {name: frame.to_local(found) for name, found in points.foods.items()}
        if rule == "floor, table's normal":
            floor = floor_beside_food(frame.to_local(points.support), list(foods.values()))
            surface = settle_under_food(flat(floor), foods.values())
        else:
            surface = flat(float(rule.split()[0]) / 1000)
    return integrate_food_volumes(foods, surface, 0.002)


def heights_above_table(view, masks, cameras) -> dict[str, float]:
    """Table flatness, and the card's, floor's and rim's height above the table in millimeters."""
    frame = table_frame(view, masks, cameras)
    local = frame.to_local(view.points.reshape(-1, 3)).reshape(view.points.shape)
    height = local[..., 2] * 1000
    food = np.any(list(masks.foods.values()), axis=0)
    vessel = masks.vessel if masks.vessel is not None else np.zeros_like(food)
    card = masks.card if masks.card is not None else np.zeros_like(food)
    seen = view.confidence > 0
    table = ~ndimage.binary_dilation(food | vessel | card, iterations=CLEARANCE_PIXELS) & seen
    dish = ndimage.binary_fill_holes(food | vessel)
    outline = local[..., :2][dish & ~ndimage.binary_erosion(dish)]
    # Least-squares circle through the Dish's outline.
    solution = np.linalg.lstsq(
        np.c_[2 * outline, np.ones(len(outline))], (outline**2).sum(axis=1), rcond=None
    )[0]
    center = solution[:2]
    bare = (
        ndimage.binary_erosion(vessel, iterations=2)
        & ~ndimage.binary_dilation(food, iterations=3)
        & seen
    )
    radius = np.linalg.norm(local[..., :2][bare] - center, axis=1) * 1000

    def band(limits: tuple[int, int]) -> float:
        inside = (radius >= limits[0]) & (radius < limits[1])
        return float(np.median(height[bare][inside])) if inside.sum() >= 30 else float("nan")

    inner_card = ndimage.binary_erosion(card, iterations=2) & seen
    return {
        "table within 3 mm": float(np.mean(np.abs(height[table]) < TABLE_TOLERANCE_M * 1000)),
        "card": float(np.median(height[inner_card])) if inner_card.sum() > 20 else float("nan"),
        "floor": band(FLOOR_BAND_MM),
        "rim": band(RIM_BAND_MM),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    args = parser.parse_args()

    sensor = FoodTable.load("sensor")
    vocabulary = Vocabulary(FoodTable.load().names)
    true: dict[str, float] = defaultdict(float)
    set_of: dict[str, str] = {}
    with open(args.captures / "foods.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            true[row["dish_id"]] += float(row["grams"])
            set_of[row["dish_id"]] = row["set"]

    header = f"{'Dish':30} {'table':>6} {'card':>5} {'floor':>6} {'rim':>5} |  true "
    print(header + "".join(f"{rule:>24}" for rule in RULES))
    mass: dict[str, dict[str, float]] = defaultdict(dict)
    for path in sorted(args.geometry.glob("*.npz")):
        dish_id = path.stem
        view, masks, cameras = load(path)
        seen = heights_above_table(view, masks, cameras)
        for rule in RULES:
            found = volumes(view, masks, cameras, rule)
            mass[rule][dish_id] = sum(
                volume * sensor.record(vocabulary.match(name)).density_g_per_ml
                for name, volume in found.items()
            )
        print(
            f"{dish_id[:30]:30} {seen['table within 3 mm']:6.0%} {seen['card']:5.1f} "
            f"{seen['floor']:6.1f} {seen['rim']:5.1f} | {true[dish_id]:5.0f} "
            + "".join(f"{mass[rule][dish_id]:24.0f}" for rule in RULES)
        )

    groups = {
        "calibration plates": [
            d for d in mass[RULES[0]] if set_of[d] == "calibration" and d not in BOWLS
        ],
        "test plates": [d for d in mass[RULES[0]] if set_of[d] == "test"],
    }
    for name, dishes in groups.items():
        print(f"\n{name}, {len(dishes)} Dishes: mean absolute mass error")
        for rule in RULES:
            error = np.array([mass[rule][d] - true[d] for d in dishes])
            print(f"  {rule:24} {np.abs(error).mean():5.1f} g, bias {error.mean():+5.1f} g")


if __name__ == "__main__":
    main()
