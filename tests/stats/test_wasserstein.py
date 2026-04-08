import numpy as np
from drift_detector.stats.wasserstein import WassersteinTest


def test_no_drift(reference_continuous, current_no_drift):
    test = WassersteinTest()
    test.fit(reference_continuous)
    result = test.compute(reference_continuous, current_no_drift)
    assert result.test_name == "wasserstein"
    # Statistic should be small (no meaningful distribution shift)
    assert result.statistic < 0.3


def test_drift_detected(reference_continuous, current_with_drift):
    test = WassersteinTest()
    test.fit(reference_continuous)
    result = test.compute(reference_continuous, current_with_drift)
    assert result.drift_detected


def test_extra_fields(reference_continuous, current_no_drift):
    result = WassersteinTest().compute(reference_continuous, current_no_drift)
    assert "raw_distance" in result.extra
    assert "ref_std" in result.extra


def test_zero_std_no_crash():
    ref = np.ones(100)  # std = 0
    cur = np.ones(100) * 1.5
    result = WassersteinTest().compute(ref, cur)
    assert result.statistic >= 0
