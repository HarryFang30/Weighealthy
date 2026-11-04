"""Measure each Dish's foods with several recognizers on one Reconstruction.

Variants:
  free       the cached free-form names and masks of the shipped runs
  menu       Qwen choosing from a Menu; --model picks the checkpoint and --menu-variant names it
  instances  SAM 3's food instances, each named from the Menu by Qwen from a crop around it
  truth      the visible foods from the labels, as an upper bound on naming
Every variant is segmented and measured on the Top-down Views, as the pipeline does. Nutrition5k
Dishes take a perfect card, a lateral scale fitted to the depth sensor (docs/adr/0012), so mass
follows from densities fitted on sensor volumes with nothing else fitted. OmniFood8K plates take
the quoted camera height, and score_recognizers.py fits one factor on its calibration samples.

Writes one JSON line per Dish to <out>/<dataset>.<tag>.<shard>.jsonl. A rerun skips finished Dishes.

    python scripts/compare_recognizers.py --dataset nutrition5k --variants free,menu,truth \
        --out runs/recognition --shard 0 --shards 2
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from weighealthy.data.nutrition5k import (
    SENSOR_FOCAL_PX,
    Nutrition5k,
    ViewSetSpec,
    load_sensor_depth,
)
from weighealthy.data.omnifood8k import OmniFood8K, dish_names
from weighealthy.domain import Dish, ViewKind, ViewMasks
from weighealthy.estimation.food_table import FoodTable
from weighealthy.estimation.points import collect_points
from weighealthy.estimation.support import fit_dish_frame, fit_support_surface, settle_under_food
from weighealthy.estimation.volume import integrate_food_volumes
from weighealthy.experiments.recognition import nutrition5k_menu, plate_dishes, visible_items
from weighealthy.experiments.reconstruction_benchmark import dish_region
from weighealthy.experiments.runner import load_records
from weighealthy.pipeline import PipelineConfig
from weighealthy.pipeline.cache import StageCache, stage_key
from weighealthy.recognition.base import RecognitionError, parse_food_list
from weighealthy.recognition.menu import MenuItems, MenuRecognizer, match_menu
from weighealthy.reconstruction import build_reconstructor
from weighealthy.reconstruction.geometry import resample_to_view
from weighealthy.scale import CameraHeightAnchor

RUNS = Path(os.environ.get("WEIGHEALTHY_RUNS", "/workspace/runs"))
DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "/workspace/datasets"))
SETTINGS = {
    "nutrition5k": {
        "config": "configs/multi_view_omega_fused.yaml",
        "cache": RUNS / "nutrition5k/cache",
        "menu_runs": [
            RUNS / f"nutrition5k/topdown/multi_view_omega_fused_{s}" for s in ("fit", "val")
        ],
        "dish_runs": [RUNS / "nutrition5k/topdown/multi_view_omega_fused_val"],
    },
    "omnifood8k": {
        "config": "configs/omnifood8k_omega_fused.yaml",
        "cache": RUNS / "omnifood8k/cache",
        "dish_lists": ["configs/omnifood8k_validation.txt", "configs/omnifood8k_calibration.txt"],
    },
}


CROP_PROMPT = """\
This photo shows one food from a plate.
Which food on this menu is it? Menu: {menu}.
Answer only with JSON in this form: {{"foods": ["menu name"]}}"""
# Instances smaller than this share of the image are left to their neighbors.
MIN_INSTANCE_SHARE = 0.002
CROP_MARGIN = 0.2


class Missing(Exception):
    pass


def _miss():
    raise Missing("not in the stage cache")


def perfect_card_scale(top, sensor_full: np.ndarray) -> float:
    """Meters per unit that match the Top-down View's widths to the depth sensor's."""
    sensor = resample_to_view(sensor_full, top)
    region = dish_region(sensor) & (top.depth > 0)
    height, width = top.depth.shape
    x0, y0, x1, y1 = top.crop_box
    u = x0 + (np.arange(width) + 0.5) / width * (x1 - x0)
    v = y0 + (np.arange(height) + 0.5) / height * (y1 - y0)
    uu, vv = np.meshgrid(u, v)
    true_x = (uu - sensor_full.shape[1] / 2) * sensor / SENSOR_FOCAL_PX
    true_y = (vv - sensor_full.shape[0] / 2) * sensor / SENSOR_FOCAL_PX
    camera = (top.points - top.world_from_camera[:3, 3]) @ top.world_from_camera[:3, :3]
    model = np.concatenate([camera[..., 0][region], camera[..., 1][region]])
    truth = np.concatenate([true_x[region], true_y[region]])
    return float(model @ truth / (model @ model))


def food_instances(segmenter, view):
    """SAM 3's instances of "food" in a View, highest score first, and its Vessel mask."""
    image = Image.open(view.path).convert("RGB")
    processor, model, device = segmenter._processor, segmenter._model, segmenter._device
    with torch.inference_mode():
        inputs = processor(images=image, return_tensors="pt").to(device)
        embeds = model.get_vision_features(pixel_values=inputs.pixel_values)
        sizes = inputs.get("original_sizes").tolist()

        def detect(prompt: str) -> tuple[np.ndarray, np.ndarray]:
            text = processor(text=prompt, return_tensors="pt").to(device)
            result = processor.post_process_instance_segmentation(
                model(vision_embeds=embeds, **text),
                threshold=segmenter._threshold,
                mask_threshold=0.5,
                target_sizes=sizes,
            )[0]
            return result["masks"].bool().cpu().numpy(), result["scores"].float().cpu().numpy()

        masks, scores = detect("food")
        vessels = [found.any(axis=0) for p in ("plate", "bowl") if len(found := detect(p)[0])]
    order = np.argsort(-scores)
    return image, masks[order], (np.logical_or.reduce(vessels) if vessels else None)


def name_instances(chat, menu, image, masks, workdir: Path, tag: str) -> dict[str, np.ndarray]:
    """Ask which Menu Item each instance is, from a crop around it; the rest of the food region
    goes to the nearest named instance, as food_masks_in_region does for named prompts."""
    prompt = CROP_PROMPT.format(menu="; ".join(menu))
    claimed = np.zeros(masks.shape[1:], dtype=int)
    names: list[str] = []
    for rank, mask in enumerate(masks):
        mask = mask & (claimed == 0)
        if mask.sum() < MIN_INSTANCE_SHARE * mask.size:
            continue
        ys, xs = np.nonzero(mask)
        dy = int((ys.max() - ys.min()) * CROP_MARGIN) + 8
        dx = int((xs.max() - xs.min()) * CROP_MARGIN) + 8
        box = (
            max(0, xs.min() - dx),
            max(0, ys.min() - dy),
            min(image.width, xs.max() + dx),
            min(image.height, ys.max() + dy),
        )
        path = workdir / f"{tag}_{rank}.jpg"
        image.crop(box).save(path, quality=92)
        try:
            found = match_menu(parse_food_list(chat.ask([path], prompt, 64)), menu)
        except RecognitionError:
            found = []
        if not found:
            continue
        if found[0] not in names:
            names.append(found[0])
        claimed[mask] = names.index(found[0]) + 1
    if not names:
        return {}
    region = masks.any(axis=0)
    nearest = ndimage.distance_transform_edt(
        claimed == 0, return_distances=False, return_indices=True
    )
    owner = np.where(claimed > 0, claimed, claimed[tuple(nearest)])
    return {name: region & (owner == index) for index, name in enumerate(names, start=1)}


def measure(reconstruction, masks, scale, measured, quantile, cell_size_m) -> dict[str, float]:
    points = collect_points(reconstruction, masks, scale, quantile, measured)
    if not any(len(p) for p in points.foods.values()):
        return {}
    frame = fit_dish_frame(points.support, points.camera_centers)
    foods = {name: frame.to_local(p) for name, p in points.foods.items() if len(p)}
    surface = settle_under_food(
        fit_support_surface(frame.to_local(points.support), foods.values()), foods.values()
    )
    volumes = integrate_food_volumes(foods, surface, cell_size_m)
    return {name: round(volume, 2) for name, volume in volumes.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SETTINGS, required=True)
    parser.add_argument("--variants", default="free,menu,truth")
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-4B")
    parser.add_argument(
        "--menu-variant", default="menu", help="Name to store the menu answers under."
    )
    parser.add_argument("--instances-variant", default="instances")
    parser.add_argument("--max-views", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dish-list", type=Path, help="Run these Dish IDs instead.")
    args = parser.parse_args()

    from weighealthy.recognition.qwen import QwenChat
    from weighealthy.segmentation.sam3 import Sam3Segmenter

    setting = SETTINGS[args.dataset]
    variants = args.variants.split(",")
    config = PipelineConfig.from_yaml(setting["config"])
    cache = StageCache(setting["cache"])
    table = FoodTable.load()
    items = MenuItems.load(table.names)
    names_of_dishes = dish_names()

    if args.dataset == "nutrition5k":
        dataset = Nutrition5k(DATA / "nutrition5k")
        labels = dataset.labels()
        menu_ids = [r["dish_id"] for run in setting["menu_runs"] for r in load_records(run)]
        menu = nutrition5k_menu([labels[i] for i in menu_ids], items, table)
        dish_ids = sorted(r["dish_id"] for run in setting["dish_runs"] for r in load_records(run))
        spec = ViewSetSpec(config.views.top_down, config.views.side_count)

        def make_dish(dish_id: str) -> Dish:
            return dataset.dish(dish_id, spec, RUNS / "nutrition5k/views")

        def truth_names(dish_id: str) -> list[str]:
            return list(visible_items(labels[dish_id], items, table))
    else:
        dataset = OmniFood8K(DATA / "omnifood8k/0-OminiFood8k")
        labels = dataset.labels()
        menu = sorted(set(names_of_dishes.values()))
        dish_ids = sorted(
            {i for path in setting["dish_lists"] for i in Path(path).read_text().split()}
        )
        make_dish = dataset.dish

        def truth_names(dish_id: str) -> list[str]:
            plate = plate_dishes(labels[dish_id], names_of_dishes)
            return list(plate or visible_items(labels[dish_id], items, table))

    if args.dish_list is not None:
        dish_ids = sorted(set(args.dish_list.read_text().split()))
    dish_ids = dish_ids[args.shard :: args.shards][: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    renamed = {"menu": args.menu_variant, "instances": args.instances_variant}
    tag = "-".join(renamed.get(v, v) for v in variants)
    output = args.out / f"{args.dataset}.{tag}.{args.shard}.jsonl"
    done = set()
    if output.exists():
        done = {json.loads(line)["dish_id"] for line in output.read_text().splitlines()}
    (args.out / f"{args.dataset}.menu.json").write_text(json.dumps(menu, indent=1))
    print(f"{len(dish_ids)} Dishes, {len(done)} done; menu of {len(menu)} items", flush=True)

    device = "cuda"
    reconstructor = build_reconstructor(
        config.reconstructor.name, config.reconstructor.model, device
    )
    segmenter = Sam3Segmenter(config.segmenter.model, device, config.segmenter.threshold)
    recognizer = chat = None
    if "menu" in variants or "instances" in variants:
        chat = QwenChat(args.model, device)
        recognizer = MenuRecognizer(chat, menu, args.max_views)
    workdir = args.out / "crops" / f"{args.dataset}.{args.shard}"
    workdir.mkdir(parents=True, exist_ok=True)
    recognizer_key = config.recognizer.model_dump_json()
    segmenter_key = config.segmenter.model_dump_json()
    quantile = config.estimation.confidence_quantile

    with open(output, "a") as handle:
        for n, dish_id in enumerate(d for d in dish_ids if d not in done):
            row: dict = {"dish_id": dish_id, "dataset": args.dataset, "variants": {}, "errors": {}}
            try:
                dish = make_dish(dish_id)
                view_ids = [view.id for view in dish.views]
                top_ids = [view.id for view in dish.views if view.kind is ViewKind.TOP_DOWN]
                try:
                    free_names = cache.food_names(
                        dish_id, stage_key(model=recognizer_key, views=view_ids), _miss
                    )
                    free_masks = cache.masks(
                        dish_id,
                        stage_key(
                            model=segmenter_key, names=free_names, views=view_ids, card=False
                        ),
                        _miss,
                    )
                except Missing:
                    # Plates outside the shipped runs, such as training plates, have no free names.
                    if "free" in variants:
                        raise
                    free_names = free_masks = None
                reconstruction = reconstructor.reconstruct(dish.views)
                if args.dataset == "nutrition5k":
                    top = reconstruction.view(top_ids[0])
                    scale = perfect_card_scale(
                        top, load_sensor_depth(dataset.top_down_depth(dish_id))
                    )
                else:
                    # The camera height needs every View's masks to find the table.
                    scale_masks = free_masks or {
                        view.id: segmenter.segment(view, truth_names(dish_id))
                        for view in dish.views
                    }
                    scale = CameraHeightAnchor(config.scale.camera_height_m).meters_per_unit(
                        reconstruction, scale_masks
                    )
                row["scale"] = scale
                top_views = [view for view in dish.views if view.id in top_ids]
                for variant in variants:
                    name = renamed.get(variant, variant)
                    try:
                        if variant == "free":
                            names, masks = free_names, free_masks
                        elif variant == "instances":
                            masks, names = {}, []
                            for view in top_views:
                                image, found, vessel = food_instances(segmenter, view)
                                foods = name_instances(
                                    chat, menu, image, found, workdir, f"{dish_id}_{view.id}"
                                )
                                masks[view.id] = ViewMasks(foods=foods, vessel=vessel)
                                names += [n for n in foods if n not in names]
                        else:
                            names = (
                                recognizer.recognize(dish.views)
                                if variant == "menu"
                                else truth_names(dish_id)
                            )
                            masks = (
                                {view.id: segmenter.segment(view, names) for view in top_views}
                                if names
                                else {}
                            )
                        measured = [v for v in top_ids if v in masks and masks[v].foods] or (
                            None if variant == "free" else []
                        )
                        volumes = (
                            measure(
                                reconstruction,
                                masks,
                                scale,
                                measured,
                                quantile,
                                config.estimation.cell_size_m,
                            )
                            if measured != []
                            else {}
                        )
                        row["variants"][name] = {"names": names, "volumes": volumes}
                    except Exception as error:  # noqa: BLE001 - one variant failing keeps the others
                        row["errors"][name] = repr(error)[:300]
            except Exception as error:  # noqa: BLE001
                if "out of memory" in str(error).lower():
                    raise
                row["errors"]["dish"] = repr(error)[:300]
                traceback.print_exc()
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if n % 20 == 0:
                print(
                    args.shard, n, dish_id, sorted(row["variants"]), list(row["errors"]), flush=True
                )
    print("COMPARE_DONE", args.dataset, args.shard, flush=True)


if __name__ == "__main__":
    main()
