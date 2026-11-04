import pytest

from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.calibration import (
    Calibration,
    apply_calibration,
    fit_calibration,
    fit_effective_densities,
    fit_item_densities,
    fit_scale_factor,
)


def _label(dish_id: str, name: str, grams: float, extra_grams: float = 0.0) -> DishLabel:
    ingredients = [IngredientLabel(name, name, grams, grams)]
    if extra_grams:
        ingredients.append(IngredientLabel("salt", "salt", extra_grams, 0.0))
    return DishLabel(dish_id, grams, grams + extra_grams, 0, 0, 0, tuple(ingredients))


def _record(dish_id: str, entry: str, volume: float, direct: tuple | None = None) -> dict:
    return {
        "dish_id": dish_id,
        "failed": False,
        "foods": [{"label": {"vocabulary_entry": entry}, "volume_ml": volume}],
        "direct": {"mass_g": direct[0], "energy_kcal": direct[1]} if direct else None,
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


def test_entries_of_one_menu_item_share_their_dominant_dishes():
    table = FoodTable.load()
    names = ["white rice", "brown rice", "country rice"]
    labels = {f"d{i}": _label(f"d{i}", name, 100.0) for i, name in enumerate(names)}
    records = [_record(f"d{i}", name, 200.0) for i, name in enumerate(names)]
    item_of = {name: name for name in table.names} | dict.fromkeys(names, "rice")

    densities = fit_item_densities(records, labels, item_of, table)

    assert densities["rice"] == pytest.approx(0.5)
    assert "white rice" not in densities
    assert fit_effective_densities(records, labels, table) == {}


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
    # Food Items take the Effective Density but not the Dish-level correction.
    assert result["foods"][0]["mass_g"] == pytest.approx(50.0)
    assert result["foods"][0]["energy_kcal"] == pytest.approx(65.0)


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


def _fusion_dishes(table: FoodTable) -> tuple[dict, list[dict]]:
    """Dishes whose truth is half the measured total and half the Direct Estimate, minus 20."""
    labels, records = {}, []
    rice = table.record("rice")
    direct_masses = [120.0, 80.0, 260.0, 200.0, 330.0, 290.0, 450.0]
    direct_energies = [150.0, 140.0, 300.0, 330.0, 360.0, 420.0, 500.0]
    for i, volume in enumerate([100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0]):
        dish_id = f"d{i}"
        mass = volume * rice.density_g_per_ml
        energy = mass * rice.energy_kcal_per_g
        labels[dish_id] = DishLabel(
            dish_id,
            0.5 * energy + 0.5 * direct_energies[i] - 20,
            0.5 * mass + 0.5 * direct_masses[i] - 20,
            0,
            0,
            0,
            (),
        )
        records.append(_record(dish_id, "rice", volume, (direct_masses[i], direct_energies[i])))
    return labels, records


def test_fusion_weighs_the_measured_totals_against_the_direct_estimate():
    table = FoodTable.load()
    labels, records = _fusion_dishes(table)

    calibration = fit_calibration(records, labels, table)

    assert calibration.fused_mass == pytest.approx((0.5, 0.5, -20.0), abs=1e-6)
    assert calibration.fused_energy == pytest.approx((0.5, 0.5, -20.0), abs=1e-6)
    for result in apply_calibration(records, calibration, table):
        assert result["mass_g"] == pytest.approx(labels[result["dish_id"]].mass_g, abs=1e-6)


def test_fusion_is_left_out_on_request():
    table = FoodTable.load()
    labels, records = _fusion_dishes(table)
    calibration = fit_calibration(records, labels, table, fuse=False)
    assert calibration.fused_mass is None
    assert calibration.fused_energy is None


def test_a_dish_without_a_direct_estimate_keeps_the_linear_correction():
    table = FoodTable.load()
    calibration = Calibration(
        {"rice": 0.5}, mass_slope=2.0, fused_mass=(0.5, 0.5, 0.0), fused_energy=(0.5, 0.5, 0.0)
    )
    records = [_record("d0", "rice", 100.0, direct=(250.0, 200.0)), _record("d1", "rice", 100.0)]

    fused, linear = apply_calibration(records, calibration, table)

    assert fused["mass_g"] == pytest.approx(0.5 * 50.0 + 0.5 * 250.0)
    assert linear["mass_g"] == pytest.approx(2.0 * 50.0)


@pytest.mark.parametrize(
    "original",
    [
        Calibration({"rice": 0.5}, energy_slope=1.2),
        Calibration({}, fused_mass=(0.5, 0.5, -20.0), fused_energy=(0.4, 0.6, -10.0)),
    ],
)
def test_calibration_round_trips_through_disk(tmp_path, original):
    original.save(tmp_path / "calibration.json")
    assert Calibration.load(tmp_path / "calibration.json") == original


def test_calibrations_from_before_fusion_still_load(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text('{"densities": {}, "mass_slope": 1.1, "mass_intercept": 5.0}')
    assert Calibration.load(path) == Calibration({}, mass_slope=1.1, mass_intercept=5.0)


def test_scale_factor_keeps_densities_and_follows_most_dishes():
    table = FoodTable.load()
    density = table.record("rice").density_g_per_ml
    labels, records = {}, []
    for i, volume in enumerate([100.0, 200.0, 300.0, 400.0, 500.0]):
        mass = volume * density
        # Every Dish weighs half the measured mass, except one far off.
        true_mass = mass * (3.0 if i == 2 else 0.5)
        labels[f"d{i}"] = DishLabel(f"d{i}", true_mass * 1.3, true_mass, 0, 0, 0, ())
        records.append(_record(f"d{i}", "rice", volume))

    rescaled = fit_scale_factor(records, labels, Calibration({"tofu": 0.9}), table)

    assert rescaled.densities == {"tofu": 0.9}
    assert rescaled.mass_slope == pytest.approx(0.5)
    assert rescaled.mass_intercept == 0.0
    assert rescaled.energy_slope == pytest.approx(
        0.5 * 1.3 / table.record("rice").energy_kcal_per_g
    )
