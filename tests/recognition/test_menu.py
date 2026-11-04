from pathlib import Path

import pytest

from weighealthy.domain import View, ViewKind
from weighealthy.estimation.food_table import FoodTable
from weighealthy.recognition.menu import MenuItems, MenuRecognizer, match_menu, menu_prompt

MENU = ["rice", "mapo tofu", "stir-fried green pepper with shredded potato"]


class FakeChat:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.asked: list[tuple[list, str]] = []

    def ask(self, image_paths, prompt, max_new_tokens=256):
        self.asked.append((list(image_paths), prompt))
        return self.answer


def test_the_prompt_lists_every_menu_item():
    prompt = menu_prompt(MENU)
    assert all(item in prompt for item in MENU)
    assert '{"foods": [' in prompt


def test_answers_take_the_menus_spelling_and_unknown_ones_are_dropped():
    answers = [
        "Rice",
        "mapo tofu.",
        "rice",
        "pizza",
        "stir fried green pepper with shredded potato",
    ]
    assert match_menu(answers, MENU) == [
        "rice",
        "mapo tofu",
        "stir-fried green pepper with shredded potato",
    ]


def test_the_recognizer_asks_about_the_menu_and_keeps_menu_items():
    views = [View("top", Path("top.jpg"), ViewKind.TOP_DOWN)] + [
        View(f"side_{i}", Path(f"side_{i}.jpg"), ViewKind.SIDE) for i in range(4)
    ]
    chat = FakeChat('{"foods": ["Mapo tofu", "noodles"]}')

    names = MenuRecognizer(chat, MENU, max_views=2).recognize(views)

    assert names == ["mapo tofu"]
    paths, prompt = chat.asked[0]
    assert paths[0] == Path("top.jpg") and len(paths) == 2
    assert "stir-fried green pepper with shredded potato" in prompt


def test_a_menu_needs_items():
    with pytest.raises(ValueError):
        MenuRecognizer(FakeChat("{}"), [])


def test_near_identical_entries_share_a_menu_item():
    items = MenuItems.load(FoodTable.load().names)

    assert items.item("white rice") == items.item("brown rice") == "rice"
    assert items.item("cheese pizza") == "pizza"
    assert items.item("mashed potatoes") == "mashed potatoes"
    assert items.item("mapo tofu") == "mapo tofu"
    assert "country rice" in items.members("rice")
    assert "leafy greens" in items.items
