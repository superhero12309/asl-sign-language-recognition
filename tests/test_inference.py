"""Regression checks that do not require weights, network downloads, or a GPU."""

import json

import numpy as np
import pytest

from app import crop_hand, load_class_names, prepare_model_input, rank_letters


class Detector:
    def __init__(self, hands):
        self.hands = hands

    def findHands(self, image, draw=False):
        return self.hands, image


def test_crop_clamps_at_image_border():
    image = np.ones((20, 30, 3), dtype=np.uint8)
    cropped = crop_hand(image, Detector([{"bbox": (-2, -2, 15, 15)}]))
    assert cropped.shape == (16, 16, 3)


@pytest.mark.parametrize("hands", [[], [{"bbox": (100, 100, 5, 5)}], [{"bbox": (0, 0, 0, 5)}]])
def test_crop_rejects_missing_or_invalid_hand(hands):
    with pytest.raises(ValueError):
        crop_hand(np.zeros((20, 30, 3), dtype=np.uint8), Detector(hands))


def test_model_input_preserves_color_aspect_ratio_and_normalization():
    image = np.full((10, 20, 3), [255, 0, 128], dtype=np.uint8)
    canvas, batch = prepare_model_input(image, 40, 40)
    assert batch.shape == (1, 40, 40, 3)
    assert batch.dtype == np.float32
    assert not canvas[:10].any()
    assert not canvas[30:].any()
    np.testing.assert_allclose(batch[0, 10, 0], [1, 0, 128 / 255])


def test_thin_image_never_resizes_to_zero_pixels():
    canvas, _ = prepare_model_input(np.ones((1000, 1, 3), dtype=np.uint8), 28, 28)
    assert canvas.any()


@pytest.mark.parametrize("names,size", [(["A", "B"], 36), (["A", "A"], 2), ([1], 1), ({"A": 0}, 1)])
def test_invalid_class_mapping_is_rejected(tmp_path, names, size):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(names), encoding="utf-8")
    with pytest.raises(ValueError):
        load_class_names(path, size)


def test_explicit_24_class_mapping_is_supported(tmp_path):
    names = list("ABCDEFGHIKLMNOPQRSTUVWXY")
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(names), encoding="utf-8")
    assert load_class_names(path, 24) == names


def test_letter_ranking_preserves_original_scores():
    scores = rank_letters([0.6, 0.15, 0.25], ["0", "A", "B"])
    assert list(scores) == ["B", "A"]
    assert scores["B"] == 0.25


@pytest.mark.parametrize("scores", [[float("nan"), 0], [-1, 2], [0.1, 0.1], [2, 3], [1]])
def test_invalid_predictions_are_rejected(scores):
    with pytest.raises(ValueError):
        rank_letters(scores, ["A", "B"])
