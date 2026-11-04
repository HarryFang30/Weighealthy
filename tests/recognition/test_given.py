import pytest

from weighealthy.recognition.given import GivenFoods


def test_given_foods_are_cleaned_like_a_model_answer():
    given = GivenFoods([" White rice", "braised pork", "white rice", ""])
    assert given.recognize([]) == ["white rice", "braised pork"]


def test_given_foods_need_a_name():
    with pytest.raises(ValueError, match="at least one food name"):
        GivenFoods([" ", ""])
