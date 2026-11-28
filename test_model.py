"""Model compatibility tests; synthetic logits test decoding, not road accuracy."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from lane_detector.config import ModelConfig, TemporalConfig, load_config
from lane_detector.models.detector import LaneDetector, decode_predictions
from lane_detector.models.network import UFLDv2
from lane_detector.models.preprocessing import preprocess, restore_full_road_points
from lane_detector.types import Lane


def predictions():
    result = {}
    for axis, grids, anchors in (("row", 200, 72), ("col", 100, 81)):
        result[f"loc_{axis}"] = torch.full((1, grids, anchors, 4), -15.0)
        result[f"loc_{axis}"][:, grids // 2] = 15.0
        result[f"exist_{axis}"] = torch.zeros((1, 2, anchors, 4))
        result[f"exist_{axis}"][:, 0] = 15.0
    return result


def test_official_architecture_shapes_without_allocating_gigabyte_weights():
    with torch.device("meta"):
        model = UFLDv2().eval()
        output = model(torch.zeros(1, 3, 320, 1600))
    assert output["loc_row"].shape == (1, 200, 72, 4)
    assert output["loc_col"].shape == (1, 100, 81, 4)
    assert output["exist_row"].shape == (1, 2, 72, 4)
    assert output["exist_col"].shape == (1, 2, 81, 4)
    state = model.state_dict()
    assert state["model.conv1.weight"].shape == (64, 3, 7, 7)
    assert state["cls.3.weight"].shape == (91224, 2048)
    assert "model.fc.weight" not in state


def test_preprocess_preserves_bgr_to_rgb_and_expected_normalization():
    image = np.zeros((90, 160, 3), np.uint8)
    image[:, :, 2] = 255
    tensor = preprocess(image)
    assert tensor.shape == (1, 3, 320, 1600)
    np.testing.assert_allclose(tensor[0, :, 0, 0],
                               [(1 - .485) / .229, -.456 / .224, -.406 / .225], rtol=1e-5)


def test_preprocess_crops_bottom_rather_than_squashing_entire_frame():
    image = np.zeros((533, 1600, 3), np.uint8)
    image[:213] = 255
    tensor = preprocess(image)
    expected = np.array([-.485 / .229, -.456 / .224, -.406 / .225])
    np.testing.assert_allclose(tensor[0, :, 0, 0], expected, rtol=1e-5)


@pytest.mark.parametrize("image", [np.zeros((5, 5)), np.zeros((5, 5, 3)),
                                    np.zeros((0, 4, 3), np.uint8)])
def test_invalid_model_input(image):
    with pytest.raises(ValueError):
        preprocess(image)


def test_decode_absent_lanes():
    assert decode_predictions(predictions()) == []


def test_decode_hybrid_anchors_and_original_coordinate_system():
    pred = predictions()
    for axis in ("row", "col"):
        pred[f"exist_{axis}"][:, 0] = -15
        pred[f"exist_{axis}"][:, 1] = 15
    lanes = decode_predictions(pred)
    assert len(lanes) == 4
    assert lanes[1].points.shape == (72, 2)
    assert lanes[0].points.shape == (81, 2)
    assert lanes[1].points[0, 1] == pytest.approx(.42)
    assert lanes[1].points[-1, 1] == 1.0
    assert lanes[1].points[0, 0] == pytest.approx(100.5 / 199)
    assert lanes[0].points[0, 0] == 0.0
    assert lanes[0].points[-1, 0] == 1.0
    assert lanes[0].points[0, 1] == pytest.approx(50.5 / 99)
    assert all(.99 < lane.reliability <= 1 for lane in lanes)


def test_missing_checkpoint_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_weights"):
        LaneDetector(ModelConfig(weights=str(tmp_path / "absent.pth")))


def test_incompatible_checkpoint_never_runs_with_random_parameters(tmp_path):
    path = tmp_path / "wrong.pth"
    torch.save({"model": {"something_else": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="CULane ResNet-18"):
        LaneDetector(ModelConfig(weights=str(path), device="cpu"))


def test_config_and_lane_validation():
    assert load_config("configs/default.toml").temporal.max_gap_seconds == .25
    with pytest.raises(ValueError):
        TemporalConfig(min_alpha=.9, max_alpha=.1)
    with pytest.raises(ValueError):
        ModelConfig(device="unknown")
    with pytest.raises(ValueError):
        Lane(np.array([[np.nan, .5]]))
    lane = Lane(np.array([[.3, .5], [.4, .9]]))
    clone = lane.clone()
    clone.points[0, 0] = .1
    assert lane.points[0, 0] == pytest.approx(.3)
    np.testing.assert_equal(Lane.from_dict(lane.to_dict()).points, lane.points)


@pytest.mark.integration
def test_real_checkpoint_on_image_and_video(tmp_path):
    """External artifacts are required; a skip is never reported as integration success."""
    weights = Path(os.environ.get("LANE_WEIGHTS", "weights/culane_res18.pth"))
    image_path = os.environ.get("LANE_TEST_IMAGE")
    video_path = os.environ.get("LANE_TEST_VIDEO")
    if not weights.is_file() or not image_path or not video_path:
        pytest.skip("Requires real checkpoint plus LANE_TEST_IMAGE and LANE_TEST_VIDEO paths.")
    image = cv2.imread(image_path)
    assert image is not None
    detector = LaneDetector(ModelConfig(weights=str(weights), device="cpu"))
    lanes = detector.predict(image)
    assert lanes, "Expected at least one lane on the supplied representative road image."
    assert all(np.isfinite(lane.points).all() for lane in lanes)
    from lane_detector.pipeline import process_media
    result = process_media(video_path, tmp_path / "integration", detector)
    assert result.output_path.is_file() and result.records_path.is_file()


def test_full_road_profile_preserves_top_of_the_image():
    image = np.zeros((533, 1600, 3), np.uint8)
    image[:213] = 255
    tensor = preprocess(image, "full_road")
    np.testing.assert_allclose(tensor[0, :, 0, 0],
                               [(1-.485)/.229, (1-.456)/.224, (1-.406)/.225], rtol=1e-5)


def test_full_road_coordinate_mapping_drops_outside_points_without_border_pinning():
    offset = (533 - 320) / 533
    points = np.array([[.1, .1], [.2, offset], [.3, offset + .5 * 320 / 533], [.4, 1.0]], np.float32)
    mapped = restore_full_road_points(points)
    np.testing.assert_allclose(mapped, [[.2, 0], [.3, .5], [.4, 1]], atol=1e-6)


def test_unknown_input_framing_is_rejected():
    with pytest.raises(ValueError, match="input_profile"):
        ModelConfig(input_profile="unknown")
    with pytest.raises(ValueError, match="input_profile"):
        preprocess(np.zeros((2, 2, 3), np.uint8), "unknown")


def test_backend_default_weights_follow_selected_architecture():
    assert ModelConfig().weights == "weights/culane_res18.pth"
    assert ModelConfig(backend="yolopv2").weights == "weights/yolopv2.pt"
    assert ModelConfig(backend="yolopv2", weights="custom.pt").weights == "custom.pt"
