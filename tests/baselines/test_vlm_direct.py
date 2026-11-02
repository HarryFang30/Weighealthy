import pytest

from fakes import FakeDirectEstimator
from weighealthy.baselines.vlm_direct import VlmDirectEstimator
from weighealthy.domain import Dish
from weighealthy.recognition.base import RecognitionError


def test_the_direct_estimate_becomes_the_dish_totals():
    estimator = VlmDirectEstimator(FakeDirectEstimator('{"mass_g": 250, "energy_kcal": 400}'))
    estimate = estimator.estimate(Dish("dish_1", ()))
    assert (estimate.mass_g, estimate.energy_kcal) == (250.0, 400.0)


def test_an_unreadable_answer_fails_the_dish():
    estimator = VlmDirectEstimator(FakeDirectEstimator("About 250 g."))
    with pytest.raises(RecognitionError):
        estimator.estimate(Dish("dish_1", ()))
