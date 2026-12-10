"""Metamorphic contracts for one fixed reference-visible point population."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics_point import fixed_support_point_skill


@pytest.mark.parametrize('half', [.05, .1, .2])
def test_support_weighted_partition_does_not_change_point_skill(half):
    # Unequal reference populations and missing observations distinguish this
    # contract from averaging group scores or weighting by observed counts.
    chunks = [(np.array([0., .03, np.nan]), 5),
              (np.array([.2, .4]), 2), (np.array([np.nan]), 7)]
    pooled = fixed_support_point_skill(np.concatenate([x for x, _ in chunks]), 14, half_skill_error=half)
    regrouped = sum(n*fixed_support_point_skill(x, n, half_skill_error=half) for x, n in chunks)/14
    assert pooled == pytest.approx(regrouped, abs=1e-14)
    assert pooled != pytest.approx(np.mean([fixed_support_point_skill(x, n, half_skill_error=half) for x, n in chunks]))


def test_worsening_an_available_error_does_not_raise_point_skill():
    errors = np.array([0., .03, .1, .2, .8, np.nan])
    baseline = fixed_support_point_skill(errors, 8)
    for index in range(5):
        degraded = errors.copy()
        degraded[index] += .15
        assert fixed_support_point_skill(degraded, 8) < baseline


def test_reference_missing_group_keeps_its_weight_after_regrouping():
    first = fixed_support_point_skill(np.array([0., .1]), 2)
    empty = fixed_support_point_skill(np.array([]), 6)
    full = fixed_support_point_skill(np.array([0., .1]), 8)
    assert full == pytest.approx((2*first+6*empty)/8)
    assert full < first
