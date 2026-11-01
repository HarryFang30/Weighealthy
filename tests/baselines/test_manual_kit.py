import pandas as pd
from PIL import Image

from weighealthy.baselines.manual_kit import export_kit, load_results, sample_dishes
from weighealthy.data.nutrition5k import DishLabel
from weighealthy.domain import Dish, View, ViewKind


def _labels(count: int) -> dict[str, DishLabel]:
    return {f"d{i:03d}": DishLabel(f"d{i:03d}", float(i), 1.0, 0, 0, 0, ()) for i in range(count)}


def test_sample_spans_every_energy_quartile():
    labels = _labels(100)
    sampled = sample_dishes(list(labels), labels, 8)
    assert len(sampled) == 8
    energies = sorted(labels[dish_id].energy_kcal for dish_id in sampled)
    assert energies[1] < 25 <= energies[2]
    assert energies[-2] >= 75


def test_sample_is_repeatable():
    labels = _labels(40)
    assert sample_dishes(list(labels), labels, 6) == sample_dishes(list(labels), labels, 6)


def test_export_writes_images_prompt_and_one_row_per_chat(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (4, 4)).save(source / "rgb.png")
    Image.new("RGB", (4, 4)).save(source / "A_001.jpg")
    dish = Dish(
        "dish_1",
        (
            View("top", source / "rgb.png", ViewKind.TOP_DOWN),
            View("A_001", source / "A_001.jpg", ViewKind.SIDE),
        ),
    )

    export_kit([dish], tmp_path / "kit")

    assert (tmp_path / "kit" / "prompt.txt").exists()
    assert (tmp_path / "kit" / "dishes" / "dish_1" / "single.png").exists()
    assert (tmp_path / "kit" / "dishes" / "dish_1" / "multi" / "A_001.jpg").exists()
    sheet = pd.read_csv(tmp_path / "kit" / "results.csv")
    assert len(sheet) == 4
    assert set(sheet["service"]) == {"claude", "chatgpt"}


def test_load_results_groups_filled_rows(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(
        "dish_id,service,mode,mass_g,energy_kcal,model,date\n"
        "d1,claude,single,200,300,opus,2026-11-02\n"
        "d2,claude,single,,,,\n"
        "d1,chatgpt,multi,100,150,gpt,2026-11-02\n"
    )
    results = load_results(path)
    assert set(results) == {"claude_single", "chatgpt_multi"}
    assert results["claude_single"].loc["d1", "mass_g"] == 200
    assert len(results["claude_single"]) == 1
