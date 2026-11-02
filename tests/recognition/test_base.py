import pytest

from weighealthy.domain import DirectEstimate, View, ViewKind
from weighealthy.recognition.base import (
    RecognitionError,
    parse_food_list,
    parse_totals,
    select_views,
)


def test_parse_food_list_reads_plain_json():
    assert parse_food_list('{"foods": ["Tomato", " lettuce "]}') == ["tomato", "lettuce"]


def test_parse_food_list_ignores_surrounding_text_and_duplicates():
    answer = 'Here you go:\n```json\n{"foods": ["rice", "rice", "egg"]}\n```'
    assert parse_food_list(answer) == ["rice", "egg"]


def test_parse_food_list_reads_an_empty_list():
    assert parse_food_list('{"foods": []}') == []


def test_parse_food_list_survives_a_missing_closing_brace():
    answer = 'Here is the list:\n```json\n{\n"foods": [\n  "arugula",\n  "tofu"\n]\n```\n'
    assert parse_food_list(answer) == ["arugula", "tofu"]


def test_parse_food_list_keeps_whole_names_from_a_truncated_answer():
    assert parse_food_list('{"foods": ["rice", "egg", "chic') == ["rice", "egg"]


@pytest.mark.parametrize(
    ("answer", "names"),
    [
        ("The foods visible are:\n\n-   Cheese\n-   Ham\n", ["cheese", "ham"]),
        ("The distinct kind of food visible is:\n\n*   **grapes**\n", ["grapes"]),
    ],
)
def test_parse_food_list_reads_a_markdown_list(answer, names):
    assert parse_food_list(answer) == names


@pytest.mark.parametrize("answer", ["I see rice.", '{"items": []}', '{"foods": [}'])
def test_parse_food_list_rejects_other_answers(answer):
    with pytest.raises(RecognitionError):
        parse_food_list(answer)


def test_parse_totals_reads_plain_json():
    assert parse_totals('{"mass_g": 250, "energy_kcal": 400.5}') == DirectEstimate(250.0, 400.5)


def test_parse_totals_reads_the_last_object_after_reasoning():
    answer = 'Rice: {"rice": 100}. In total:\n```json\n{"mass_g": 250, "energy_kcal": 400}\n```'
    assert parse_totals(answer) == DirectEstimate(250.0, 400.0)


@pytest.mark.parametrize(
    "answer", ["About 250 g.", '{"mass_g": 250}', '{"mass_g": "a lot", "energy_kcal": 1}']
)
def test_parse_totals_rejects_other_answers(answer):
    with pytest.raises(RecognitionError):
        parse_totals(answer)


def _views(side_count: int, top: bool = True) -> list[View]:
    views = [View("top", "top.png", ViewKind.TOP_DOWN)] if top else []
    return views + [View(f"s{i}", f"s{i}.jpg", ViewKind.SIDE) for i in range(side_count)]


def test_select_views_prefers_top_down_and_spreads_the_rest():
    selected = select_views(_views(8), 4)
    assert [view.id for view in selected] == ["top", "s0", "s2", "s5"]


def test_select_views_keeps_everything_when_under_the_limit():
    assert len(select_views(_views(2), 4)) == 3


def test_select_views_without_top_down():
    assert [view.id for view in select_views(_views(4, top=False), 2)] == ["s0", "s2"]
