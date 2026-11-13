import pytest

from weighealthy.domain import UNKNOWN
from weighealthy.recognition.vocabulary import Vocabulary

NAMES = [
    "bell peppers",
    "blueberries",
    "blueberry pie",
    "brown rice",
    "cherry tomatoes",
    "chicken",
    "cucumbers",
    "fried eggs",
    "eggs",
    "grilled chicken",
    "lettuce",
    "mixed greens",
    "mushroom",
    "pepper",
    "pineapple",
    "rice",
    "salmon",
    "smoked salmon",
    "spinach (raw)",
    "tomatoes",
    "tomato soup",
]


@pytest.mark.parametrize(
    ("name", "entry"),
    [
        ("lettuce", "lettuce"),
        ("Brown Rice", "brown rice"),
        ("tomato", "tomatoes"),
        ("cherry tomato", "cherry tomatoes"),
        ("fried egg", "fried eggs"),
        ("cucumber slices", "cucumbers"),
        ("pineapple chunks", "pineapple"),
        ("spinach", "spinach (raw)"),
        ("egg", "eggs"),
        ("salad greens", "mixed greens"),
        ("blueberry", "blueberries"),
        ("mushrooms", "mushroom"),
        ("peppers", "bell peppers"),
        ("pepper", "bell peppers"),
        ("red peppers", "bell peppers"),
        ("kung pao chicken", "chicken"),
        ("grilled salmon fillet", "salmon"),
        ("zzz unknown thing", UNKNOWN),
    ],
)
def test_match(name, entry):
    assert Vocabulary(NAMES).match(name) == entry
