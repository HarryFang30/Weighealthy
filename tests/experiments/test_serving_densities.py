import pytest

from weighealthy.data.captures import WeighedFood
from weighealthy.domain import DishEstimate, FoodEstimate, FoodLabel
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.serving_densities import (
    WeighedServing,
    describe_fit,
    dish_masses,
    fit_serving_densities,
    left_out_masses,
    measure_servings,
)


def _serving(
    dish_id: str, food: str, grams: float, volume_ml: float, entry: str = ""
) -> WeighedServing:
    return WeighedServing(dish_id, food, grams, {entry or food: volume_ml})


def _measured(name: str, entry: str, volume_ml: float) -> FoodEstimate:
    return FoodEstimate(FoodLabel(name, entry), volume_ml, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_a_weighed_food_takes_the_volume_measured_under_its_names():
    estimate = DishEstimate(
        "fruit",
        (
            _measured("cantaloupe", "cantaloupe", 60.0),
            _measured("honeydew melon", "honeydew melons", 40.0),
            _measured("rice", "rice", 90.0),
        ),
    )
    weighed = [
        WeighedFood("melon", 80.0, ("cantaloupe", "honeydew melon")),
        WeighedFood("rice", 45.0, ("rice",)),
        WeighedFood("tofu", 30.0, ("tofu",)),
    ]

    melon, rice, tofu = measure_servings("fruit", weighed, estimate)

    assert melon.volumes_ml == {"cantaloupe": 60.0, "honeydew melons": 40.0}
    assert melon.density == pytest.approx(0.8)
    assert (rice.dish_id, rice.food, rice.grams, rice.density) == ("fruit", "rice", 45.0, 0.5)
    # No Food Mask was found for the tofu, so it has no density.
    assert tofu.volumes_ml == {} and tofu.density is None


def test_a_density_is_the_median_over_the_dishes_a_food_was_weighed_on():
    servings = [
        _serving("a", "rice", 50.0, 100.0),
        _serving("b", "rice", 60.0, 100.0),
        _serving("c", "rice", 90.0, 100.0),
    ]

    fit = fit_serving_densities(servings)

    assert fit.densities == {"rice": pytest.approx(0.6)}
    assert fit.used["rice"] == servings
    assert fit.unused == []


def test_a_food_measured_under_two_entries_gives_both_its_density():
    melon = WeighedServing("fruit", "melon", 80.0, {"cantaloupe": 60.0, "honeydew melons": 40.0})

    fit = fit_serving_densities([melon, _serving("plate", "melon", 70.0, 100.0, "cantaloupe")])

    assert fit.densities == {
        "cantaloupe": pytest.approx(0.75),
        "honeydew melons": pytest.approx(0.8),
    }


def test_a_serving_that_gives_no_density_is_left_out_with_the_reason():
    servings = [
        _serving("burger", "beef", 51.0, 7.0),
        WeighedServing("plate", "tofu", 30.0, {}),
        _serving("drink", "cola", 227.0, 300.0, "unknown"),
        _serving("bowl", "rice", 50.0, 100.0),
    ]

    fit = fit_serving_densities(servings)

    assert fit.densities == {"rice": pytest.approx(0.5)}
    reasons = {serving.food: reason for serving, reason in fit.unused}
    assert "hidden" in reasons["beef"]
    assert "no Food Volume" in reasons["tofu"]
    assert "Vocabulary" in reasons["cola"]


def test_dish_masses_take_the_table_where_no_density_was_fitted():
    table = FoodTable.load().with_densities({"rice": 0.5, "tofu": 0.75})
    servings = [_serving("a", "rice", 0.0, 100.0), _serving("a", "tofu", 0.0, 40.0)]

    assert dish_masses(servings, {"rice": 0.6}, table) == {"a": pytest.approx(60.0 + 30.0)}


def test_a_dish_is_scored_without_the_dishes_that_share_its_servings():
    table = FoodTable.load().with_densities({"rice": 0.5})
    servings = [
        _serving("first", "rice", 60.0, 100.0),
        # The same 60 g of rice, photographed again with other food around it.
        _serving("again", "rice", 60.0, 120.0),
        _serving("other", "rice", 80.0, 100.0),
    ]

    masses = left_out_masses(servings, table)

    # "first" and "again" take the density of "other" alone, and "other" the median of theirs.
    assert masses["first"] == pytest.approx(0.8 * 100.0)
    assert masses["again"] == pytest.approx(0.8 * 120.0)
    assert masses["other"] == pytest.approx(0.55 * 100.0)


def test_a_food_weighed_on_no_other_dish_keeps_the_table_density_when_left_out():
    table = FoodTable.load().with_densities({"tofu": 0.75})

    assert left_out_masses([_serving("only", "tofu", 90.0, 100.0)], table) == {
        "only": pytest.approx(75.0)
    }


def test_a_fit_is_described_by_the_mass_error_it_leaves():
    table = FoodTable.load().with_densities({"rice": 0.5, "tofu": 0.75})
    servings = [
        _serving("first", "rice", 60.0, 100.0),
        _serving("other", "rice", 80.0, 100.0),
        _serving("other", "tofu", 90.0, 100.0),
    ]

    report = describe_fit(servings, fit_serving_densities(servings), table)

    assert "rice                          2        2   0.50   0.70" in report
    assert "tofu                          1        1   0.75   0.90" in report
    # Table: |50 - 60| and |50 + 75 - 170|. Fitted: |70 - 60| and |70 + 90 - 170|.
    # Left out: "first" takes the rice of "other", 0.8, and "other" that of "first", 0.6, with
    # the table's tofu: |80 - 60| and |60 + 75 - 170|.
    assert "27.5 g with the table's densities, 10.0 g with the fitted ones" in report
    assert "and 27.5 g with each Dish left out of its own fit" in report
    assert "Weighed as one serving only, so left out they take the table's density: tofu" in report
    assert f"{'first':40}     60.0       50       70       80" in report
    assert f"{'other':40}    170.0      125      160      135" in report
    assert "Denser" not in report


def test_a_fit_says_which_densities_are_too_high_to_be_a_whole_food():
    servings = [_serving("wrap", "turkey", 73.0, 48.0), _serving("bowl", "rice", 50.0, 100.0)]

    report = describe_fit(servings, fit_serving_densities(servings), FoodTable.load())

    assert "Denser than 1.2 g/ml" in report
    assert report.splitlines()[3].endswith("out of sight: turkey")
