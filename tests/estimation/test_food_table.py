import json

import pytest

from weighealthy.domain import TOTAL_FIELDS, UNKNOWN, FoodLabel
from weighealthy.estimation.food_table import FoodTable, read_densities
from weighealthy.estimation.nutrition import estimate_dish


def test_table_joins_nutrition_and_density():
    record = FoodTable.load().record("olive oil")
    assert record.group == "oils_fats"
    assert record.energy_kcal_per_g == pytest.approx(8.84)
    assert record.density_g_per_ml == pytest.approx(0.92)


def test_table_excludes_non_foods():
    names = FoodTable.load().names
    assert "deprecated" not in names
    assert "plate only" not in names
    assert len(names) == 550


def test_unknown_entries_get_typical_values():
    record = FoodTable.load().record(UNKNOWN)
    assert record.name == UNKNOWN
    assert 0 < record.density_g_per_ml < 1.2
    assert 0.1 < record.energy_kcal_per_g < 5


def test_a_record_turns_grams_into_the_totals_an_estimate_states():
    record = FoodTable.load().record("olive oil")
    amounts = record.amounts(10.0)

    assert tuple(amounts) == TOTAL_FIELDS
    assert amounts["mass_g"] == 10.0
    assert amounts["energy_kcal"] == pytest.approx(10.0 * record.energy_kcal_per_g)
    assert amounts["fat_g"] == pytest.approx(10.0 * record.fat_g_per_g)


def test_with_densities_overrides_only_given_entries():
    table = FoodTable.load().with_densities({"rice": 0.5})
    assert table.record("rice").density_g_per_ml == 0.5
    assert table.record("olive oil").density_g_per_ml == pytest.approx(0.92)


def test_fitted_densities_are_read_from_the_file_a_fit_wrote(tmp_path):
    path = tmp_path / "densities.json"
    path.write_text(json.dumps({"densities": {"rice": 0.5, "tofu": 1}, "servings": {}}))

    assert read_densities(path) == {"rice": 0.5, "tofu": 1.0}


def test_sensor_densities_replace_literature_where_the_sensor_measured_them():
    literature, sensor = FoodTable.load(), FoodTable.load("sensor")
    # ADR 0008 reports grapes at 1.03 g/ml on sensor volumes. No food in tofu's group was measured.
    assert sensor.record("grapes").density_g_per_ml == pytest.approx(1.03, abs=0.005)
    assert sensor.record("tofu").density_g_per_ml == literature.record("tofu").density_g_per_ml
    assert sensor.record("grapes").energy_kcal_per_g == pytest.approx(
        literature.record("grapes").energy_kcal_per_g
    )
    assert all(0.02 <= sensor.record(name).density_g_per_ml <= 1.6 for name in sensor.names)


def test_estimate_dish_converts_volume_and_skips_empty_foods():
    table = FoodTable.load().with_densities({"rice": 0.5})
    labels = [FoodLabel("white rice", "rice"), FoodLabel("sauce", UNKNOWN)]
    estimate = estimate_dish("dish_1", labels, {"white rice": 200.0, "sauce": 0.0}, table)

    assert len(estimate.foods) == 1
    assert estimate.mass_g == pytest.approx(100.0)
    assert estimate.energy_kcal == pytest.approx(130.0)
    assert estimate.carb_g == pytest.approx(28.0)
