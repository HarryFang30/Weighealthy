import pytest

from weighealthy.recognition.base import RecognitionError
from weighealthy.recognition.given import GivenFoods, UnnamedFoods


def test_given_foods_are_cleaned_like_a_model_answer():
    given = GivenFoods([" White rice", "braised pork", "white rice", ""])
    assert given.recognize([]) == ["white rice", "braised pork"]


def test_given_foods_need_a_name():
    with pytest.raises(ValueError, match="at least one food name"):
        GivenFoods([" ", ""])


def test_given_foods_key_the_cache_by_their_names():
    assert GivenFoods(["Rice", "egg"]).cache_key == GivenFoods(["rice ", "egg"]).cache_key
    assert GivenFoods(["rice"]).cache_key != GivenFoods(["egg"]).cache_key


def test_unnamed_foods_ask_for_names():
    with pytest.raises(RecognitionError, match="Name the foods"):
        UnnamedFoods().recognize([])
