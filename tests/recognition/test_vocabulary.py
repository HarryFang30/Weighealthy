import pytest

from weighealthy.recognition.vocabulary import UNKNOWN, Vocabulary

NAMES = [
    "brown rice",
    "cherry tomatoes",
    "chicken",
    "cucumbers",
    "fried eggs",
    "eggs",
    "grilled chicken",
    "lettuce",
    "mixed greens",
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
        ("kung pao chicken", "chicken"),
        ("grilled salmon fillet", "salmon"),
        ("zzz unknown thing", UNKNOWN),
    ],
)
def test_match(name, entry):
    assert Vocabulary(NAMES).match(name) == entry
