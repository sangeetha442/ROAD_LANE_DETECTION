"""YOLOPv2 mask geometry tests; synthetic masks do not measure road accuracy."""

from pathlib import Path
import os
import warnings

import cv2
import numpy as np
import pytest
import torch

from lane_detector.config import ModelConfig
from lane_detector.models.yolopv2 import (
    YoloPv2Detector,
    mask_to_lanes,
    preprocess_image,
    restore_lane_probability,
)


def test_preprocessing_keeps_whole_image_and_uses_rgb_zero_one_normalization():
    image = np.zeros((80, 120, 3), np.uint8)
    image[:, :, 2] = 255
    image[-10:, :, :] = (255, 0, 0)
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 384, 640)
    np.testing.assert_allclose(tensor[0, :, 0, 0], [114 / 255] * 3)
    np.testing.assert_allclose(tensor[0, :, 12, 0], [1, 0, 0])
    np.testing.assert_allclose(tensor[0, :, 371, 0], [0, 0, 1])


@pytest.mark.parametrize("frame", [np.zeros((8, 8)), np.zeros((8, 8, 3)),
                                    np.zeros((0, 8, 3), np.uint8)])
def test_invalid_preprocessing_inputs(frame):
    with pytest.raises(ValueError, match="BGR uint8"):
        preprocess_image(frame)


def test_probability_mapping_removes_padding_and_preserves_confidence_without_sigmoid():
    head = torch.zeros((1, 1, 384, 640))
    head[:, :, :12, :] = 1
    head[:, :, 372:, :] = 1
    head[:, :, 12:372, 160:320] = .8
    mapped = restore_lane_probability(head, 180, 320)
    assert mapped.shape == (180, 320)
    assert mapped[:, :70].max() == 0
    assert mapped[:, 90:150].min() == pytest.approx(.8)
    assert mapped[:, 180:].max() == 0


def test_separate_paint_components_are_never_joined_across_dashed_gaps():
    probability = np.zeros((200, 300), np.float32)
    probability[20:60, 80:85] = .9
    probability[110:180, 80:85] = .85
    original = probability.copy()
    lanes = mask_to_lanes(probability)
    assert len(lanes) == 2
    first, second = sorted(lanes, key=lambda lane: lane.points[0, 1])
    assert first.points[0, 1] == pytest.approx(20 / 199)
    assert first.points[-1, 1] == pytest.approx(59 / 199)
    assert second.points[0, 1] == pytest.approx(110 / 199)
    assert second.points[-1, 1] == pytest.approx(179 / 199)
    assert not any(np.any((lane.points[:, 1] > 60 / 199) &
                         (lane.points[:, 1] < 110 / 199)) for lane in lanes)
    np.testing.assert_array_equal(probability, original)


def test_measured_centerline_stays_on_curved_component_and_includes_endpoint():
    probability = np.zeros((400, 600), np.float32)
    for row in range(70, 391):
        x = int(80 + .001 * (row - 70) ** 2)
        probability[row, x:x + 5] = .9
    lanes = mask_to_lanes(probability)
    assert len(lanes) == 1
    points = np.rint(lanes[0].points * (599, 399)).astype(int)
    assert points[0, 1] == 70
    assert points[-1, 1] == 390
    assert all(probability[y, x] == pytest.approx(.9) for x, y in points)
    assert lanes[0].model_score == pytest.approx(.9)
    assert lanes[0].sharpness == pytest.approx(.8)
    assert lanes[0].reliability == pytest.approx(.86)


def test_branched_component_medians_use_actual_painted_pixels():
    probability = np.zeros((100, 100), np.float32)
    probability[20:80, 20:24] = .9
    probability[20:80, 60:64] = .9
    probability[20:24, 20:64] = .9
    lane = mask_to_lanes(probability)[0]
    pixels = np.rint(lane.points * 99).astype(int)
    assert all(probability[y, x] > .5 for x, y in pixels)


def test_small_noise_and_horizontal_fragments_are_not_returned_as_lane_segments():
    probability = np.zeros((100, 100), np.float32)
    probability[2:4, 2:4] = 1
    probability[20:22, 30:90] = .9
    assert mask_to_lanes(probability) == []


@pytest.mark.parametrize("head", [torch.zeros((1, 2, 384, 640)),
                                   torch.full((1, 1, 384, 640), float("nan")),
                                   torch.full((1, 1, 384, 640), 1.1)])
def test_invalid_probability_head_fails_instead_of_drawing_predictions(head):
    with pytest.raises(ValueError, match="YOLOPv2"):
        restore_lane_probability(head, 80, 120)


def test_missing_checkpoint_error_identifies_backend():
    with pytest.raises(FileNotFoundError, match="--backend yolopv2"):
        YoloPv2Detector(ModelConfig(weights="weights/test-nonexistent-yolopv2.pt", backend="yolopv2"))


@pytest.mark.integration
def test_official_yolopv2_checkpoint_on_supplied_road_image():
    weights = Path(os.environ.get("YOLOPV2_WEIGHTS", "weights/yolopv2.pt"))
    image_path = os.environ.get("LANE_TEST_IMAGE")
    if not weights.is_file() or not image_path:
        pytest.skip("Requires official YOLOPv2 weights and LANE_TEST_IMAGE.")
    image = cv2.imread(image_path)
    assert image is not None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        detector = YoloPv2Detector(ModelConfig(weights=str(weights), device="cpu", backend="yolopv2"))
    assert not any("`torch.jit.load` is deprecated" in str(item.message) for item in captured)
    lanes = detector.predict(image)
    assert lanes, "Expected visible marking segments on supplied representative road image."
    assert all(np.isfinite(lane.points).all() and np.ptp(lane.points[:, 1]) > 0 for lane in lanes)
    assert detector.prediction_unit == "lane marking segments"
