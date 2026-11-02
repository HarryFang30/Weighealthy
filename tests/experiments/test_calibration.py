import pytest

from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.calibration import (
    Calibration,
    apply_calibration,
    fit_calibration,
    fit_effective_densities,
)


def _label(dish_id: str, name: str, grams: float, extra_grams: float = 0.0) -> DishLabel:
    ingredients = [IngredientLabel(name, name, grams, grams)]
    if extra_grams:
        ingredients.append(IngredientLabel("salt", "salt", extra_grams, 0.0))
    return DishLabel(dish_id, grams, grams + extra_grams, 0, 0, 0, tuple(ingredients))


def _record(dish_id: str, entry: str, volume: float) -> dict:
    return {
        "dish_id": dish_id,
        "failed": False,
        "foods": [{"label": {"vocabulary_entry": entry}, "volume_ml": volume}],
    }


def test_calibration_needs_successful_estimates():
    failed = {**_record("d0", "rice", 0.0), "failed": True}
    with pytest.raises(ValueError, match="successful"):
        fit_calibration([failed], {}, FoodTable.load())


def test_effective_density_comes_from_dominant_dishes_and_spreads_to_the_group():
    table = FoodTable.load()
    labels = {f"d{i}": _label(f"d{i}", "carrot", 100.0) for i in range(3)}
    records = [_record(f"d{i}", "carrot", 250.0) for i in range(3)]

    densities = fit_effective_densities(records, labels, table)

    assert densities["carrot"] == pytest.approx(0.4)
    assert densities["broccoli"] == pytest.approx(0.4)
    assert "rice" not in densities


def test_too_few_dominant_dishes_keep_the_literature_density():
    table = FoodTable.load()
    labels = {"d0": _label("d0", "carrot", 100.0)}
    assert fit_effective_densities([_record("d0", "carrot", 250.0)], labels, table) == {}


def test_mixed_dishes_are_not_used_for_density():
    table = FoodTable.load()
    labels = {f"d{i}": _label(f"d{i}", "carrot", 50.0, extra_grams=50.0) for i in range(3)}
    records = [_record(f"d{i}", "carrot", 250.0) for i in range(3)]
    assert fit_effective_densities(records, labels, table) == {}


def test_apply_uses_stored_volumes_and_the_linear_correction():
    table = FoodTable.load()
    calibration = Calibration({"rice": 0.5}, mass_slope=2.0, mass_intercept=10.0)
    [result] = apply_calibration([_record("d0", "rice", 100.0)], calibration, table)
    assert result["mass_g"] == pytest.approx(2.0 * 50.0 + 10.0)
    assert result["energy_kcal"] == pytest.approx(65.0)


def test_fit_calibration_learns_hidden_calories():
    table = FoodTable.load()
    labels, records = {}, []
    for i, volume in enumerate([100.0, 200.0, 300.0, 400.0]):
        dish_id = f"d{i}"
        mass = volume * table.record("rice").density_g_per_ml
        labels[dish_id] = DishLabel(dish_id, mass * 1.3 + 40, mass, 0, 0, 0, ())
        records.append(_record(dish_id, "rice", volume))

    calibration = fit_calibration(records, labels, table)

    assert calibration.energy_intercept == pytest.approx(40.0, abs=1e-6)
    assert calibration.mass_slope == pytest.approx(1.0)


def test_the_correction_follows_most_dishes_rather_than_one_outlier():
    table = FoodTable.load()
    labels, records = {}, []
    for i, volume in enumerate([100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0]):
        dish_id = f"d{i}"
        mass = volume * table.record("rice").density_g_per_ml
        energy = mass * 1.3 + 40 + (1000 if i == 3 else 0)
        labels[dish_id] = DishLabel(dish_id, energy, mass, 0, 0, 0, ())
        records.append(_record(dish_id, "rice", volume))

    calibration = fit_calibration(records, labels, table)

    assert calibration.energy_slope == pytest.approx(1.3 / table.record("rice").energy_kcal_per_g)
    assert calibration.energy_intercept == pytest.approx(40.0, abs=1e-6)


def test_calibration_round_trips_through_disk(tmp_path):
    original = Calibration({"rice": 0.5}, energy_slope=1.2)
    original.save(tmp_path / "calibration.json")
    assert Calibration.load(tmp_path / "calibration.json") == original
