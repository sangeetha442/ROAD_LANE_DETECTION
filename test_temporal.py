"""Behavioral tests use synthetic curves, not claims about model accuracy."""

import numpy as np
import pytest

from lane_detector.config import TemporalConfig
from lane_detector.temporal import VideoRefiner
from lane_detector.temporal.smoothing import blend_curves, curve_distance
from lane_detector.types import Lane


def lane(x=0.4, low=0.45, high=1.0, quality=0.95, reverse=False):
    rows = np.linspace(low, high, 20)
    points = np.column_stack([x + 0.12 * (1 - rows), rows]).astype(np.float32)
    if reverse:
        points = points[::-1].copy()
    return Lane(points=points, model_score=quality, sharpness=quality)


def bottom_x(result):
    return float(result.points[-1, 0])


def test_adaptive_reduces_stationary_jitter():
    refiner = VideoRefiner()
    positions = 0.4 + 0.012 * (-1.0) ** np.arange(50)
    refined = [bottom_x(refiner.update([lane(x)], i / 30)[0]) for i, x in enumerate(positions)]
    assert np.std(refined[5:]) < np.std(positions[5:]) * 0.6


def test_coherent_turn_follows_faster_than_fixed_smoothing():
    adaptive, fixed = VideoRefiner(), VideoRefiner(mode="fixed")
    positions = [0.4] * 4 + list(np.arange(0.41, 0.50, 0.01))
    for i, x in enumerate(positions):
        a = adaptive.update([lane(x)], i / 30)[0]
        f = fixed.update([lane(x)], i / 30)[0]
    assert abs(bottom_x(a) - positions[-1]) < abs(bottom_x(f) - positions[-1]) * 0.5


def test_tracks_ignore_detection_order_and_never_share_id():
    refiner = VideoRefiner()
    initial = refiner.update([lane(0.3), lane(0.35)], 0.0)
    result = refiner.update([lane(0.351), lane(0.301)], 0.03)
    assert [item.track_id for item in result] == [item.track_id for item in initial]
    assert bottom_x(result[0]) < bottom_x(result[1])
    assert len({item.track_id for item in result}) == 2


def test_matching_partial_curves_uses_only_shared_support():
    refiner = VideoRefiner(mode="raw")
    full = refiner.update([lane()], 0.0)[0]
    partial = refiner.update([lane(0.401, low=0.62, high=0.95, reverse=True)], 0.03)[0]
    assert partial.track_id == full.track_id
    assert np.min(partial.points[:, 1]) >= 0.62
    assert np.max(partial.points[:, 1]) <= 0.95


def test_nonoverlap_is_not_a_match_and_blending_does_not_extend_support():
    assert np.isinf(curve_distance(lane(high=0.6).points, lane(low=0.8).points, 0.12))
    previous, current = lane(low=0.7), lane(x=0.42, low=0.45)
    result = blend_curves(previous.points, current.points, 0.2)
    unsupported = current.points[:, 1] < 0.7
    np.testing.assert_array_equal(result[unsupported], current.points[unsupported])


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_missing_estimate_expires_by_video_time(fps):
    refiner = VideoRefiner()
    refiner.update([lane()], 0.0)
    observed = refiner.update([lane()], 1 / fps)[0]
    first = refiner.update([], 1 / fps + 0.05)[0]
    later = refiner.update([], 1 / fps + 0.15)[0]
    assert first.status == "estimated"
    assert first.track_id == observed.track_id
    assert 0 < later.reliability < first.reliability < observed.reliability
    assert refiner.update([], 1 / fps + 0.251) == []


def test_estimates_cannot_reinforce_themselves_and_reacquisition_works():
    refiner = VideoRefiner()
    refiner.update([lane()], 0.0)
    observed = refiner.update([lane()], 0.03)[0]
    estimate = refiner.update([], 0.1)[0]
    result = refiner.update([estimate], 0.2)[0]
    assert result.status == "estimated"
    assert result.reliability < estimate.reliability
    returned = refiner.update([lane(0.402)], 0.23)[0]
    assert returned.status == "observed"
    assert returned.track_id == observed.track_id
    assert returned.reliability > result.reliability


@pytest.mark.parametrize("mode", ["raw", "fixed"])
def test_baselines_do_not_fill_missing_detections(mode):
    refiner = VideoRefiner(mode=mode)
    refiner.update([lane()], 0.0)
    refiner.update([lane()], 0.03)
    assert refiner.update([], 0.06) == []


def test_one_off_or_very_unreliable_detections_are_not_retained():
    refiner = VideoRefiner()
    refiner.update([lane()], 0)
    assert refiner.update([], 0.03) == []
    refiner.reset()
    refiner.update([lane(quality=0.01)], 0)
    refiner.update([lane(quality=0.01)], 0.03)
    assert refiner.update([], 0.06) == []


def test_reset_and_timestamp_reversal_clear_history():
    refiner = VideoRefiner()
    refiner.update([lane()], 2.0)
    refiner.update([lane()], 2.03)
    refiner.reset()
    assert refiner.update([], 0.0) == []
    first = refiner.update([lane(0.7)], 1.0)[0]
    assert first.track_id == 1
    result = refiner.update([lane(0.2)], 0.5)
    assert len(result) == 1
    assert result[0].track_id == 1
    assert bottom_x(result[0]) == pytest.approx(0.2)


def test_sustained_absence_resets_ids():
    refiner = VideoRefiner(TemporalConfig(reset_after_seconds=0.4))
    refiner.update([lane()], 0)
    refiner.update([], 0.1)
    refiner.update([], 0.6)
    assert refiner.update([lane(0.6)], 0.7)[0].track_id == 1


def test_ambiguous_curve_passes_through_without_temporal_processing():
    ambiguous = Lane(points=np.array([[0.3, 0.5], [0.4, 0.9], [0.6, 0.6]], dtype=np.float32))
    output = VideoRefiner().update([ambiguous], 0)
    assert len(output) == 1
    assert output[0].track_id is None
    np.testing.assert_array_equal(output[0].points, ambiguous.points)


def test_zero_retention_keeps_smoothing_consecutive_observations():
    refiner = VideoRefiner(TemporalConfig(max_gap_seconds=0))
    first = refiner.update([lane()], 0)[0]
    second = refiner.update([lane(0.41)], 0.03)[0]
    assert second.track_id == first.track_id
    assert 0.4 < bottom_x(second) < 0.41
    assert refiner.update([], 0.06) == []


def test_raw_preserves_observed_geometry_and_does_not_mutate_input():
    observation = lane()
    before = observation.points.copy()
    refiner = VideoRefiner(mode="raw")
    refiner.update([observation], 0)
    result = refiner.update([lane(0.42)], 0.03)[0]
    np.testing.assert_allclose(result.points, lane(0.42).points)
    np.testing.assert_array_equal(observation.points, before)
    result.points[:] = 0
    assert not np.all(observation.points == 0)


def test_invalid_time_and_unknown_mode_fail_clearly():
    with pytest.raises(ValueError, match="timestamp"):
        VideoRefiner().update([lane()], float("nan"))
    with pytest.raises(ValueError, match="mode"):
        VideoRefiner(mode="unknown")
