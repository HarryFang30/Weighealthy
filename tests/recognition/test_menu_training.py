import json
import random

from weighealthy.recognition.menu_training import (
    MIN_MENU,
    MenuExample,
    render,
    sample_menu,
    sample_views,
)

MENU = tuple(f"dish {i}" for i in range(60))
EXAMPLE = MenuExample(
    "plate_1",
    top_views=("cam3.jpg", "cam4.jpg"),
    other_views=("cam0.jpg", "cam1.jpg", "cam2.jpg", "cam5.jpg"),
    truth=("dish 7", "dish 3"),
    menu=MENU,
)


def test_a_sampled_menu_holds_the_truth_among_others():
    rng = random.Random(0)
    for _ in range(50):
        menu = sample_menu(EXAMPLE.truth, MENU, rng)
        assert set(EXAMPLE.truth) <= set(menu)
        assert MIN_MENU <= len(menu) <= len(MENU)
        assert len(set(menu)) == len(menu)


def test_a_small_menu_is_used_whole():
    menu = sample_menu(["a"], ["a", "b", "c"], random.Random(0))
    assert sorted(menu) == ["a", "b", "c"]


def test_views_start_from_a_top_down_view():
    rng = random.Random(1)
    for _ in range(20):
        views = sample_views(EXAMPLE, 2, rng)
        assert views[0] in EXAMPLE.top_views
        assert len(views) == len(set(views)) == 2


def test_the_answer_lists_the_truth_heaviest_first():
    paths, prompt, answer = render(EXAMPLE, random.Random(2))
    assert json.loads(answer) == {"foods": ["dish 7", "dish 3"]}
    assert "dish 7" in prompt and "dish 3" in prompt
    assert len(paths) == 2
