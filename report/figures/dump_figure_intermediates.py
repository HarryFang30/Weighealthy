"""Run one Nutrition5k Dish through the pipeline stage by stage and save what each stage produced.

The Method figure's panels (Food Masks, VGGT-Omega depth, metric points over the Support
Surface, height columns) and its output table come from this dump of validation Dish
dish_1563308428. Run it on the GPU server, where the stage cache already holds that Dish's food
names, Food Masks and Direct Estimate:

    WEIGHEALTHY_MODELS=/workspace/models CUDA_VISIBLE_DEVICES=1 \
        python report/figures/dump_figure_intermediates.py

It writes <dish>.npz, <dish>_sides.npz, <dish>_side_masks.npz and <dish>.json to OUT.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from weighealthy import cli
from weighealthy.data.nutrition5k import Nutrition5k
from weighealthy.domain import FoodLabel
from weighealthy.estimation import volume as vol
from weighealthy.estimation.food_table import FoodTable
from weighealthy.estimation.nutrition import estimate_dish
from weighealthy.estimation.points import collect_points
from weighealthy.estimation.support import (
    fit_dish_frame,
    fit_support_surface,
    settle_under_food,
)
from weighealthy.pipeline import PipelineConfig
from weighealthy.pipeline.build import build_anchor
from weighealthy.pipeline.cache import StageCache, stage_key
from weighealthy.pipeline.pipeline import _measured_views
from weighealthy.recognition.vocabulary import Vocabulary
from weighealthy.reconstruction import build_reconstructor

DISH = "dish_1563308428"
OUT = Path("/workspace/runs/figure_dump")
CONFIG = Path("/workspace/Weighealthy/configs/multi_view_omega_fused.yaml")
DATA = Path("/workspace/datasets/nutrition5k")
VIEWS = Path("/workspace/runs/nutrition5k/views")
CACHE = Path("/workspace/runs/nutrition5k/cache")
RUNS = Path("/workspace/runs/nutrition5k/topdown")


def cache_miss():
    raise RuntimeError("cache miss: run the configuration on this Dish first")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    config = PipelineConfig.from_yaml(CONFIG)
    dataset = Nutrition5k(DATA)
    dish = dataset.dish(DISH, config.views.spec(), VIEWS)
    view_ids = [view.id for view in dish.views]

    cache = StageCache(CACHE)
    recognizer_key = stage_key(model=config.recognizer.model_dump_json(), views=view_ids)
    names = cache.food_names(DISH, recognizer_key, cache_miss)
    mask_key = stage_key(
        model=config.segmenter.cache_key(), names=names, views=view_ids, card=False
    )
    masks = cache.masks(DISH, mask_key, cache_miss)
    direct_model = config.model_dump_json(include={"recognizer": {"model"}, "direct": True})
    direct = cache.direct_estimate(DISH, stage_key(model=direct_model, views=view_ids), cache_miss)

    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, "cuda"
    )
    reconstruction = reconstructor.reconstruct(dish.views)
    meters_per_unit = build_anchor(config.scale).meters_per_unit(reconstruction, masks)
    measured = _measured_views(dish, masks)
    points = collect_points(
        reconstruction, masks, meters_per_unit, config.estimation.confidence_quantile, measured
    )
    frame = fit_dish_frame(points.support, points.camera_centers)
    local_foods = {name: frame.to_local(found) for name, found in points.foods.items()}
    local_support = frame.to_local(points.support)
    surface = settle_under_food(
        fit_support_surface(local_support, local_foods.values()), local_foods.values()
    )
    cell = config.estimation.cell_size_m
    volumes = vol.integrate_food_volumes(local_foods, surface, cell)

    # The same height grid integrate_food_volumes builds, kept for drawing.
    food_names = [name for name, found in local_foods.items() if len(found)]
    every_point = np.concatenate([local_foods[name] for name in food_names])
    origin = every_point[:, :2].min(axis=0)
    shape = tuple(((every_point[:, :2].max(axis=0) - origin) / cell).astype(int) + 1)
    surfaces = [vol._top_surfaces(local_foods[name], origin, shape, cell) for name in food_names]
    observed = np.stack([seen for seen, _ in surfaces])
    filled = np.stack([closed for _, closed in surfaces])
    tops = np.where(np.isfinite(observed).any(axis=0), observed, filled)
    covered = np.isfinite(tops).any(axis=0)
    winner = np.argmax(np.nan_to_num(tops, nan=-np.inf), axis=0)
    top = np.take_along_axis(tops, winner[None], axis=0)[0]
    rows, columns = np.indices(shape)
    support = surface.height_at(origin[0] + (rows + 0.5) * cell, origin[1] + (columns + 0.5) * cell)
    height = np.clip(np.nan_to_num(top - support), 0, vol.MAX_FOOD_HEIGHT_M)

    table = FoodTable.load(config.estimation.densities)
    vocabulary = Vocabulary(table.names)
    labels = tuple(FoodLabel(name, vocabulary.match(name)) for name in names)
    estimate = estimate_dish(DISH, labels, volumes, table)

    # The Top-down View's whole point map in the Dish frame, with its colours.
    top_id = measured[0] if measured else view_ids[0]
    top_view = reconstruction.view(top_id)
    rows_px, columns_px = top_view.depth.shape
    x0, y0, x1, y1 = top_view.crop_box
    photo_path = next(view.path for view in dish.views if view.id == top_id)
    photo = Image.open(photo_path).convert("RGB").crop((x0, y0, x1, y1))
    rgb = np.asarray(photo.resize((columns_px, rows_px), Image.BILINEAR))
    local_all = frame.to_local(top_view.points.reshape(-1, 3) * meters_per_unit)

    np.savez_compressed(
        OUT / f"{DISH}.npz",
        names=np.array(food_names),
        all_names=np.array(names),
        top_masks=np.stack([masks[top_id].foods[name] for name in food_names]),
        vessel=masks[top_id].vessel if masks[top_id].vessel is not None else np.zeros(0),
        depth=top_view.depth,
        confidence=top_view.confidence,
        crop_box=np.array(top_view.crop_box),
        local_all=local_all.reshape(rows_px, columns_px, 3),
        rgb=rgb,
        support=local_support,
        height=height,
        covered=covered,
        winner=winner,
        origin=origin,
        cell=cell,
        **{f"food_{i}": local_foods[name] for i, name in enumerate(food_names)},
    )
    side_ids = [view_id for view_id in view_ids if view_id != top_id]
    side_depths = {view_id: reconstruction.view(view_id).depth for view_id in side_ids}
    side_crops = {
        f"crop_{view_id}": np.array(reconstruction.view(view_id).crop_box) for view_id in side_ids
    }
    np.savez_compressed(OUT / f"{DISH}_sides.npz", **side_depths, **side_crops)
    side_masks = {
        f"{view_id}__{i}": masks[view_id].foods[name]
        for view_id in side_ids
        for i, name in enumerate(food_names)
        if name in masks[view_id].foods
    }
    np.savez_compressed(OUT / f"{DISH}_side_masks.npz", **side_masks)

    truth = dataset.labels()[DISH]
    summary = {
        "top_id": top_id,
        "side_ids": side_ids,
        "names": names,
        "meters_per_unit": meters_per_unit,
        "volumes_ml": volumes,
        "raw": [
            {
                "name": food.label.name,
                "entry": food.label.vocabulary_entry,
                "ml": food.volume_ml,
                "g": food.mass_g,
                "kcal": food.energy_kcal,
            }
            for food in estimate.foods
        ],
        "direct": None
        if direct is None
        else {"mass_g": direct.mass_g, "energy_kcal": direct.energy_kcal},
        "truth": [truth.mass_g, truth.energy_kcal],
    }
    # The calibrated and fused record of this Dish from the validation run measured the same way.
    records = cli._load_run(
        RUNS / "multi_view_omega_fused_val", RUNS / "multi_view_omega_fused_fit/calibration.json"
    )
    summary["calibrated_record"] = next(r for r in records if r["dish_id"] == DISH)
    (OUT / f"{DISH}.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
