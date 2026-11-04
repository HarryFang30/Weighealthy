import math

import pytest

from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.recognition import (
    naming_score,
    nutrition5k_menu,
    plate_dishes,
    visible_items,
)
from weighealthy.recognition.menu import MenuItems

TABLE = FoodTable.load()
ITEMS = MenuItems.load(TABLE.names)


def _label(*parts: tuple[str, str, float]) -> DishLabel:
    ingredients = tuple(IngredientLabel(i, name, grams, 0.0) for i, name, grams in parts)
    return DishLabel("dish_1", 0.0, sum(g for _, _, g in parts), 0, 0, 0, ingredients)


def test_visible_items_leave_out_oil_and_traces_and_merge_entries():
    label = _label(
        ("a", "chicken thighs", 100.0),
        ("b", "white rice", 60.0),
        ("c", "brown rice", 20.0),
        ("d", "olive oil", 20.0),
        ("e", "broccoli", 5.0),
    )
    assert visible_items(label, ITEMS, TABLE) == {"chicken": 100.0, "rice": 80.0}


def test_a_menu_holds_what_any_dish_shows():
    labels = [_label(("a", "white rice", 100.0)), _label(("b", "steak", 90.0))]
    assert nutrition5k_menu(labels, ITEMS, TABLE) == ["beef", "rice"]


def test_plates_are_scored_by_their_weighed_dishes():
    names = {"0": "cooked rice", "1": "mapo tofu"}
    plate = _label(("0", "rice", 150.0), ("1", "tofu", 90.0))
    raw = _label(("Tofu", "tofu", 300.0), ("Cooking oil", "oil", 20.0))

    assert plate_dishes(plate, names) == {"cooked rice": 150.0, "mapo tofu": 90.0}
    assert plate_dishes(raw, names) == {}


def test_naming_score_weighs_by_grams():
    score = naming_score(["rice", "fish"], {"chicken": 100.0, "rice": 50.0})
    assert not score.main_named
    assert score.mass_recall == pytest.approx(1 / 3)
    assert score.precision == pytest.approx(0.5)
    assert math.isnan(naming_score([], {"rice": 50.0}).precision)
