from weighealthy.data.nutrition5k import DishLabel, IngredientLabel
from weighealthy.data.scan_chains import infer_scan_chains, validation_split


def _label(timestamp: int, ingredients: list[str], mass: float) -> DishLabel:
    return DishLabel(
        dish_id=f"dish_{timestamp}",
        energy_kcal=mass,
        mass_g=mass,
        fat_g=0,
        carb_g=0,
        protein_g=0,
        ingredients=tuple(IngredientLabel(name, name, 1.0, 1.0) for name in ingredients),
    )


def test_chain_links_growing_dishes_close_in_time():
    labels = [
        _label(1000, ["rice"], 100),
        _label(1040, ["rice", "egg"], 150),
        _label(1090, ["rice", "egg", "salt"], 151),
    ]
    assert infer_scan_chains(labels) == [["dish_1000", "dish_1040", "dish_1090"]]


def test_chain_breaks_on_time_gap_or_unrelated_contents():
    labels = [
        _label(1000, ["rice"], 100),
        _label(5000, ["rice", "egg"], 150),
        _label(5040, ["apple"], 80),
    ]
    assert infer_scan_chains(labels) == [["dish_1000"], ["dish_5000"], ["dish_5040"]]


def test_validation_split_keeps_whole_chains_on_one_side():
    labels = {}
    for chain in range(20):
        base = 100_000 * chain
        for step in range(3):
            label = _label(base + step, ["rice", "egg", "salt"][: step + 1], 100 + step)
            labels[label.dish_id] = label

    fit, validation = validation_split(labels, labels, fraction=0.2, seed=1)

    assert set(fit) | set(validation) == set(labels)
    assert not set(fit) & set(validation)
    assert len(validation) == 12
    chains_in_validation = {int(dish_id.split("_")[1]) // 100_000 for dish_id in validation}
    chains_in_fit = {int(dish_id.split("_")[1]) // 100_000 for dish_id in fit}
    assert not chains_in_validation & chains_in_fit
