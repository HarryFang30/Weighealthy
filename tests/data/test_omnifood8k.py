import pytest

from sample_datasets import write_omnifood8k
from weighealthy.data.omnifood8k import KJ_PER_KCAL, OmniFood8K, dish_entries
from weighealthy.domain import ViewKind
from weighealthy.estimation.food_table import FoodTable


def test_splits_name_samples_as_dishes(tmp_path):
    dataset = OmniFood8K(write_omnifood8k(tmp_path))
    assert dataset.split("train") == ["omnifood8k_2", "omnifood8k_9"]
    assert dataset.split("test") == ["omnifood8k_80"]


def test_a_dish_has_six_views_and_two_from_above(tmp_path):
    dish = OmniFood8K(write_omnifood8k(tmp_path)).dish("omnifood8k_80")
    assert [view.id for view in dish.views] == [f"camera_{i}" for i in range(6)]
    assert [view.id for view in dish.views if view.kind is ViewKind.TOP_DOWN] == [
        "camera_3",
        "camera_4",
    ]
    assert all(view.path.exists() for view in dish.views)


def test_labels_convert_kilojoules_and_name_each_dish(tmp_path):
    labels = OmniFood8K(write_omnifood8k(tmp_path)).labels()

    plate = labels["omnifood8k_80"]
    assert plate.mass_g == pytest.approx(173.5)
    assert plate.energy_kcal == pytest.approx(1339.2 / KJ_PER_KCAL)
    assert [(part.name, part.grams) for part in plate.ingredients] == [
        ("rice", 120.0),
        ("grapes", 53.5),
    ]
    assert labels["omnifood8k_2"].ingredients[0].name == "tofu"


def test_totals_come_from_the_split_files_and_raw_ingredients_match_the_vocabulary(tmp_path):
    single = OmniFood8K(write_omnifood8k(tmp_path)).labels()["omnifood8k_9"]
    # The table's fat cell reads "l"; the split file has the number.
    assert single.fat_g == pytest.approx(2.0)
    assert [part.name for part in single.ingredients] == ["tofu"]


def test_every_mapped_dish_is_a_food_table_entry():
    names = set(FoodTable.load().names)
    entries = dish_entries()
    assert len(entries) == 166
    assert set(entries.values()) <= names
