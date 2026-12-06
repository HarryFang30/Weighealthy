"""Build chat-baseline kits for OmniFood8K and the phone captures, in the baseline kit's layout.

Each kit holds dishes/<id>/multi/ with the photos, prompt.txt, an empty results.csv for
scripts/ask_chat_baselines.py, and labels.csv with the true totals. Run it where the datasets
are, then copy the kits to the machine that asks the chat models:

    python scripts/build_chat_kits.py --omnifood8k $OMNIFOOD8K --captures captures \
        --prompt runs/baseline_kit/prompt.txt --output runs/chat_kits

OmniFood8K: the 100 samples a factor is fitted on (configs/omnifood8k_calibration.txt) and the
400 it is scored on (configs/omnifood8k_validation.txt), all six cameras.
Phone captures: the test plates, Top-down View first. Their energy has no label, so labels.csv
gives each food's weighed grams times its Food Table energy per gram.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from weighealthy.data.omnifood8k import OmniFood8K
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import PipelineConfig
from weighealthy.recognition.vocabulary import Vocabulary

SHEET = ["dish_id", "service", "mode", "mass_g", "energy_kcal", "model", "date"]


def read_rows(path: Path) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def start_kit(output: Path, name: str, prompt: str) -> Path:
    kit = output / name
    if kit.exists():
        shutil.rmtree(kit)
    (kit / "dishes").mkdir(parents=True)
    (kit / "prompt.txt").write_text(prompt)
    return kit


def finish_kit(kit: Path, rows: list[list], service: str) -> None:
    with open(kit / "results.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SHEET)
        writer.writerows([row[0], service, "multi", "", "", "", ""] for row in rows)
    with open(kit / "labels.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dish_id", "set", "mass_g", "energy_kcal"])
        writer.writerows(rows)


def omnifood8k_kit(root: Path, lists: dict[str, Path], output: Path, prompt: str, service: str):
    dataset = OmniFood8K(root)
    labels = dataset.labels()
    kit = start_kit(output, "omnifood8k", prompt)
    rows = []
    for set_name, path in lists.items():
        for dish_id in path.read_text().split():
            folder = kit / "dishes" / dish_id / "multi"
            folder.mkdir(parents=True)
            for view in dataset.dish(dish_id).views:
                shutil.copy(view.path, folder / view.path.name)
            label = labels[dish_id]
            rows.append([dish_id, set_name, label.mass_g, label.energy_kcal])
    finish_kit(kit, rows, service)
    return len(rows)


def phone_kit(captures: Path, config: Path, output: Path, prompt: str, service: str):
    table = FoodTable.load(PipelineConfig.from_yaml(config).estimation.densities)
    vocabulary = Vocabulary(table.names)
    foods = read_rows(captures / "foods.csv")
    weighed = {row["dish_id"]: float(row["mass_g"]) for row in read_rows(captures / "labels.csv")}

    def energy(row: dict) -> float:
        name = row["names"].split(";")[0] or row["food"].replace("_", " ")
        return table.record(vocabulary.match(name)).amounts(float(row["grams"]))["energy_kcal"]

    kit = start_kit(output, "phone", prompt)
    rows = []
    for dish_id in sorted(d for d in weighed if d.startswith("test_")):
        folder = kit / "dishes" / dish_id / "multi"
        folder.mkdir(parents=True)
        shutil.copy(captures / dish_id / "top.jpg", folder / "rgb.jpg")  # asked first
        for side in sorted((captures / dish_id / "views").iterdir()):
            shutil.copy(side, folder / side.name)
        kcal = sum(energy(row) for row in foods if row["dish_id"] == dish_id)
        rows.append([dish_id, "test", weighed[dish_id], kcal])
    finish_kit(kit, rows, service)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--omnifood8k", type=Path, required=True, help="Folder that holds 8036/.")
    parser.add_argument("--captures", type=Path, required=True, help="Phone captures folder.")
    parser.add_argument("--prompt", type=Path, required=True, help="The baseline kit's prompt.txt.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/capture_mcard.yaml"))
    parser.add_argument("--service", default="chatgpt", help="Service name in results.csv.")
    args = parser.parse_args()

    prompt = args.prompt.read_text()
    lists = {
        "calibration": Path("configs/omnifood8k_calibration.txt"),
        "evaluation": Path("configs/omnifood8k_validation.txt"),
    }
    samples = omnifood8k_kit(args.omnifood8k, lists, args.output, prompt, args.service)
    plates = phone_kit(args.captures, args.config, args.output, prompt, args.service)
    print(f"omnifood8k: {samples} samples; phone: {plates} plates")


if __name__ == "__main__":
    main()
