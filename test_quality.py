"""Geometry acceptance checks reject artifacts rather than fitting invented lanes."""

import json

import numpy as np
import pytest

from lane_detector.config import TemporalConfig
from lane_detector.temporal import VideoRefiner
from lane_detector.temporal.quality import assess_lane
from lane_detector.types import Lane


def curve():
    rows = np.linspace(.42, 1, 40)
    return Lane(np.column_stack([.3 + .4 * (rows - .42) ** 2, rows]),
                model_score=.95, sharpness=.9)


def oscillatory_curve():
    rows = np.linspace(.43, .8, 37)
    return Lane(np.column_stack([.4 + .15 * (-1.0) ** np.arange(len(rows)), rows]),
                model_score=.73, sharpness=.12)


def test_oscillatory_model_output_is_rejected_with_finite_exportable_diagnostics():
    assessment = assess_lane(oscillatory_curve())
    assert not assessment.accepted
    assert "excessive_curve_oscillation" in assessment.reasons
    assert "abrupt_horizontal_jump" in assessment.reasons
    assert assessment.metrics["curve_ratio"] > 2.5
    json.dumps(assessment.to_dict(), allow_nan=False)


@pytest.mark.parametrize("lane", [
    curve(),
    Lane(np.column_stack([np.full(30, .4), np.linspace(.4, 1, 30)])),
    Lane(np.array([[.1, .9], [.2, .85], [.3, .86], [.4, .8], [.5, .75]])),
])
def test_smooth_straight_curved_and_nonmonotonic_outer_lanes_are_accepted(lane):
    assert assess_lane(lane).accepted


def test_low_quality_is_an_acceptance_signal_not_a_geometry_rewrite():
    original = curve()
    weak = original.clone(model_score=.05, sharpness=.05)
    assert assess_lane(weak).reasons == ("low_model_quality",)
    assert VideoRefiner().update([weak], 0) == []
    np.testing.assert_array_equal(weak.points, original.points)


def test_adaptive_rejects_bad_initial_observation_without_mutating_raw_data():
    observation = oscillatory_curve()
    before = observation.points.copy()
    assert VideoRefiner().update([observation], 0) == []
    np.testing.assert_array_equal(observation.points, before)
    assert observation.track_id is None
    assert observation.status == "observed"


@pytest.mark.parametrize("mode", ["raw", "fixed"])
def test_baseline_modes_preserve_unfiltered_first_observation(mode):
    observation = oscillatory_curve()
    output = VideoRefiner(mode=mode).update([observation], 0)
    assert len(output) == 1
    np.testing.assert_array_equal(output[0].points, observation.points)


def test_rejected_current_frame_can_only_use_short_lived_supported_history():
    refiner = VideoRefiner()
    refiner.update([curve()], 0)
    observed = refiner.update([curve()], .04)[0]
    result = refiner.update([oscillatory_curve()], .08)
    assert len(result) == 1
    assert result[0].status == "estimated"
    assert result[0].track_id == observed.track_id
    np.testing.assert_array_equal(result[0].points, observed.points)
    assert result[0].reliability < observed.reliability
    assert refiner.update([oscillatory_curve()], .3) == []


def test_degenerate_curve_rejected_and_diagnostics_stay_finite():
    assessment = assess_lane(Lane(np.array([[.4, .6], [.4, .6]])))
    assert not assessment.accepted
    assert "insufficient_curve_extent" in assessment.reasons
    json.dumps(assessment.to_dict(), allow_nan=False)


def test_configurable_geometry_limits_do_not_change_the_input_curve():
    observation = oscillatory_curve()
    config = TemporalConfig(max_curve_ratio=100, max_short_step=.5)
    assert assess_lane(observation, config).accepted
