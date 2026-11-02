import pytest

from weighealthy.baselines.vlm_direct import parse_totals
from weighealthy.recognition.base import RecognitionError


def test_parse_totals_reads_plain_json():
    assert parse_totals('{"mass_g": 250, "energy_kcal": 400.5}') == (250.0, 400.5)


def test_parse_totals_reads_the_last_object_after_reasoning():
    answer = 'Rice: {"rice": 100}. In total:\n```json\n{"mass_g": 250, "energy_kcal": 400}\n```'
    assert parse_totals(answer) == (250.0, 400.0)


@pytest.mark.parametrize(
    "answer", ["About 250 g.", '{"mass_g": 250}', '{"mass_g": "a lot", "energy_kcal": 1}']
)
def test_parse_totals_rejects_other_answers(answer):
    with pytest.raises(RecognitionError):
        parse_totals(answer)
