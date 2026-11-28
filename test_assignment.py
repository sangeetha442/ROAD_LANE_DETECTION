"""Assignment must stay tractable with numerous segmentation fragments."""

import itertools

import numpy as np

from lane_detector.temporal.tracking import _assign


def test_matching_prioritizes_cardinality_before_distance():
    costs = np.array([[.01, .02], [.02, np.inf]])
    assert _assign(costs, .05) == {0: 1, 1: 0}


def test_rectangular_and_empty_assignments():
    assert _assign(np.full((3, 2), np.inf), .05) == {}
    assert _assign(np.empty((0, 4)), .05) == {}
    costs = np.array([[.04], [.01], [.03]])
    assert _assign(costs, .05) == {1: 0}


def test_many_components_do_not_require_exponential_search():
    costs = np.full((45, 50), .04)
    np.fill_diagonal(costs, .001)
    result = _assign(costs, .05)
    assert result == {i: i for i in range(45)}


def test_small_assignments_match_exhaustive_optimum():
    rng = np.random.default_rng(42)
    for rows, columns in [(2, 3), (3, 2), (3, 3)]:
        for _ in range(12):
            costs = rng.uniform(0, .1, (rows, columns))
            actual = _assign(costs, .06)
            feasible = []
            for choices in itertools.product(range(-1, columns), repeat=rows):
                used = [choice for choice in choices if choice >= 0]
                if len(used) != len(set(used)):
                    continue
                if any(costs[i,j] > .06 for i,j in enumerate(choices) if j>=0):
                    continue
                feasible.append((-len(used), sum(costs[i,j] for i,j in enumerate(choices) if j>=0)))
            expected = min(feasible)
            assert -len(actual) == expected[0]
            assert np.isclose(sum(costs[i,j] for i,j in actual.items()), expected[1])
