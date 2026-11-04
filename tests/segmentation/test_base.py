import numpy as np

from weighealthy.segmentation.base import (
    ScoredMask,
    exclusive_food_masks,
    fit_prompt,
    food_masks_in_region,
    merge_instances,
    split_by_evidence,
    strongest_instance,
)

CONFIDENT = 0.5


def _instances(*rows: tuple[list[bool], float]) -> tuple[np.ndarray, np.ndarray]:
    masks = np.array([[row] for row, _ in rows], dtype=bool).reshape(len(rows), 1, -1)
    return masks, np.array([score for _, score in rows])


def test_merge_instances_unions_masks_and_keeps_best_score():
    masks = np.array([[[True, False]], [[False, True]]])
    merged = merge_instances(masks, np.array([0.6, 0.9]))
    assert merged.mask.tolist() == [[True, True]]
    assert np.isclose(merged.score, 0.9)


def test_merge_instances_returns_none_without_detections():
    assert merge_instances(np.zeros((0, 2, 2), dtype=bool), np.zeros(0)) is None


def test_contested_pixels_go_to_the_highest_score():
    rice = ScoredMask(np.array([[True, True, False]]), 0.7)
    egg = ScoredMask(np.array([[False, True, True]]), 0.9)
    masks = exclusive_food_masks({"rice": rice, "egg": egg})
    assert masks["rice"].tolist() == [[True, False, False]]
    assert masks["egg"].tolist() == [[False, True, True]]
    assert list(masks) == ["rice", "egg"]


def test_a_weakly_named_food_still_covers_the_food_region():
    region = np.array([[True, True, True, False]])
    masks = food_masks_in_region(
        {"lettuce": _instances(([True, False, False, False], 0.3))}, region, CONFIDENT
    )
    assert masks["lettuce"].tolist() == [[True, True, True, False]]


def test_weak_instances_count_only_inside_the_food_region():
    region = np.array([[True, False, False, False]])
    masks = food_masks_in_region(
        {"lettuce": _instances(([True, True, True, True], 0.3))}, region, CONFIDENT
    )
    assert masks["lettuce"].tolist() == [[True, False, False, False]]


def test_confident_instances_may_extend_beyond_the_food_region():
    region = np.array([[True, False, False, False]])
    masks = food_masks_in_region(
        {"grapes": _instances(([False, False, False, True], 0.9))}, region, CONFIDENT
    )
    assert masks["grapes"].tolist() == [[True, False, False, True]]


def test_unclaimed_food_joins_the_nearest_food_mask():
    region = np.array([[True, True, True, True, True, True]])
    masks = food_masks_in_region(
        {
            "rice": _instances(([True, False, False, False, False, False], 0.9)),
            "egg": _instances(([False, False, False, False, False, True], 0.8)),
        },
        region,
        CONFIDENT,
    )
    assert masks["rice"].tolist() == [[True, True, True, False, False, False]]
    assert masks["egg"].tolist() == [[False, False, False, True, True, True]]


def test_a_food_region_with_no_named_mask_goes_to_the_first_name():
    region = np.array([[True, True, False]])
    # With no detections, SAM 3 returns an empty stack at its own mask size, not the image's.
    empty = (np.zeros((0, 288, 288), dtype=bool), np.zeros(0))
    masks = food_masks_in_region({"pork ribs": empty, "cabbage": empty}, region, CONFIDENT)
    assert list(masks) == ["pork ribs"]
    assert masks["pork ribs"].tolist() == region.tolist()


def test_without_a_food_region_only_named_masks_remain():
    masks = food_masks_in_region(
        {"rice": _instances(([True, False], 0.3))},
        None,
        CONFIDENT,
    )
    assert masks["rice"].tolist() == [[True, False]]


def test_no_names_give_no_food_masks():
    assert food_masks_in_region({}, np.array([[True]]), CONFIDENT) == {}


def test_strongest_instance_keeps_only_the_best_detection():
    masks = np.zeros((2, 2, 2), dtype=bool)
    masks[0, 0, 0] = masks[1, 1, 1] = True
    assert strongest_instance(masks, np.array([0.2, 0.6])).tolist() == [
        [False, False],
        [False, True],
    ]
    assert strongest_instance(np.zeros((0, 2, 2), dtype=bool), np.zeros(0)) is None


def test_evidence_split_gives_each_pixel_to_its_strongest_name():
    region = np.ones((2, 4), dtype=bool)
    evidence = np.array(
        [
            [[0.9, 0.9, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]],
            [[0.1, 0.1, 0.8, 0.8], [0.1, 0.1, 0.8, 0.8]],
        ]
    )
    masks = split_by_evidence(region, evidence, ["rice", "tofu"])
    assert masks["rice"][:, :2].all() and not masks["rice"][:, 2:].any()
    assert masks["tofu"][:, 2:].all()


def test_a_weakly_scored_name_still_claims_where_it_scores_best():
    region = np.ones((1, 4), dtype=bool)
    evidence = np.array([[[0.9, 0.9, 0.9, 0.8]], [[0.0, 0.0, 0.2, 0.3]]])
    masks = split_by_evidence(region, evidence, ["rice", "bamboo shoots with meat"])
    assert masks["bamboo shoots with meat"].tolist() == [[False, False, False, True]]


def test_evidence_split_stays_inside_the_food_region():
    region = np.array([[True, True, False]])
    evidence = np.array([[[0.5, 0.2, 0.9]], [[0.1, 0.6, 0.9]]])
    masks = split_by_evidence(region, evidence, ["rice", "egg"])
    assert masks["rice"].tolist() == [[True, False, False]]
    assert masks["egg"].tolist() == [[False, True, False]]
    assert split_by_evidence(np.zeros((1, 3), dtype=bool), evidence, ["rice", "egg"]) == {}


def test_a_long_prompt_loses_words_from_the_end_until_it_fits():
    def tokenizer(text):  # one token per word, plus start and end
        return {"input_ids": [0] * (len(text.split()) + 2)}

    long = "stir-fried green pepper with shredded potato and carrot"
    assert fit_prompt(tokenizer, long, limit=6) == "stir-fried green pepper with"
    assert fit_prompt(tokenizer, "rice", limit=6) == "rice"
    assert fit_prompt(tokenizer, "one-very-long-word", limit=2) == "one-very-long-word"
