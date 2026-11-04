import pandas as pd
import pytest

from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.evaluation.metrics import (
    error_metrics,
    food_errors,
    food_metrics,
    metrics_table,
    paired_difference,
    split_error,
)


def _frame(mass: list[float], energy: list[float], **extra) -> pd.DataFrame:
    ids = [f"d{i}" for i in range(len(mass))]
    return pd.DataFrame({"mass_g": mass, "energy_kcal": energy, **extra}, index=ids)


def test_mae_percent_uses_the_mean_of_the_ground_truth():
    truth = _frame([100.0, 300.0], [200.0, 200.0])
    predicted = _frame([110.0, 270.0], [200.0, 100.0], failed=[False, True])

    metrics = error_metrics(predicted, truth)

    assert metrics["mass_g_mae"] == pytest.approx(20.0)
    assert metrics["mass_g_mae_pct"] == pytest.approx(10.0)
    assert metrics["energy_kcal_mae"] == pytest.approx(50.0)
    assert metrics["failure_rate"] == pytest.approx(0.5)
    assert metrics["dishes"] == 2


def test_paired_difference_favors_the_more_accurate_run():
    truth = _frame([100.0] * 50, [100.0] * 50)
    accurate = _frame([101.0] * 50, [100.0] * 50)
    worse = _frame([120.0] * 50, [100.0] * 50)

    result = paired_difference(accurate, worse, truth, "mass_g")

    assert result["difference"] == pytest.approx(-19.0)
    assert result["ci_high"] < 0


def test_metrics_table_lists_each_run():
    truth = _frame([100.0], [100.0])
    table = metrics_table({"multi_view": error_metrics(truth, truth)})
    assert "multi_view" in table
    assert "0.0%" in table
    assert "Per-food" not in table


def _food(entry: str, mass: float) -> dict:
    return {"label": {"name": entry, "vocabulary_entry": entry}, "mass_g": mass}


def _labels() -> dict[str, DishLabel]:
    ingredients = (
        IngredientLabel("i1", "rice", 120.0, 0.0),
        IngredientLabel("i2", "chicken", 30.0, 0.0),
    )
    return {"d0": DishLabel("d0", 0.0, 150.0, 0.0, 0.0, 0.0, ingredients)}


def test_food_errors_count_misses_and_extra_foods_in_full():
    record = {"dish_id": "d0", "foods": [_food("rice", 100.0), _food("cheese", 50.0)]}

    errors = food_errors([record], _labels())

    # Rice is 20 g short, cheese is not on the Dish, and chicken was not named.
    assert errors.loc["d0", "food_error_g"] == pytest.approx(20.0 + 50.0 + 30.0)
    assert errors.loc["d0", "recognized_share"] == pytest.approx(120.0 / 150.0)


def test_a_dish_without_food_items_misses_its_whole_mass():
    metrics = food_metrics([{"dish_id": "d0", "foods": []}], _labels(), {"rice": "grains"})
    assert metrics["food_error_g"] == pytest.approx(150.0)
    assert metrics["food_error_pct"] == pytest.approx(100.0)
    assert metrics["recognized_share"] == 0.0
    assert metrics["group_split_error"] == 1.0


def test_group_split_error_compares_shares_not_totals():
    groups = {"rice": "grains", "chicken": "meats", "cheese": "cheese"}
    record = {"dish_id": "d0", "foods": [_food("rice", 100.0), _food("cheese", 50.0)]}
    doubled = {"dish_id": "d0", "foods": [_food("rice", 200.0), _food("cheese", 100.0)]}

    split = food_errors([record], _labels(), groups).loc["d0", "group_split_error"]

    # Grains are 2/3 against 0.8, cheese 1/3 against 0, and meats 0 against 0.2.
    assert split == pytest.approx(0.5 * (0.8 - 2 / 3 + 1 / 3 + 0.2))
    assert food_errors([doubled], _labels(), groups).loc["d0", "group_split_error"] == (
        pytest.approx(split)
    )


def test_metrics_table_adds_the_per_food_error_when_present():
    truth = _frame([100.0], [100.0])
    table = metrics_table(
        {
            "a": {**error_metrics(truth, truth), "food_error_g": 12.5, "group_split_error": 0.25},
            "b": error_metrics(truth, truth),
        }
    )
    assert "Per-food error (g) | Group split |" in table
    assert "| 12.5 | 0.250 |" in table
    assert "| - | - |" in table


def test_split_error_is_the_share_of_mass_on_the_wrong_food():
    true = {"rice": 150.0, "mapo tofu": 50.0}
    assert split_error({"rice": 300.0, "mapo tofu": 100.0}, true) == pytest.approx(0.0)
    assert split_error({"rice": 200.0}, true) == pytest.approx(0.25)
    assert split_error({"noodles": 200.0}, true) == pytest.approx(1.0)
    assert split_error({}, true) == 1.0
