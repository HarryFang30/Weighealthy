import numpy as np

from weighealthy.segmentation.base import ScoredMask, exclusive_food_masks, merge_instances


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
