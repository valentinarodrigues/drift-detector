import numpy as np
import pytest
from drift_detector.stats.ks import KSTest


def test_no_drift(reference_continuous, current_no_drift):
    result = KSTest().compute(reference_continuous, current_no_drift)
    assert result.test_name == "ks"
    assert result.p_value is not None
    assert not result.drift_detected


def test_drift_detected(reference_continuous, current_with_drift):
    result = KSTest().compute(reference_continuous, current_with_drift)
    assert result.drift_detected
    assert result.p_value < 0.05


def test_alpha_respected():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(0.5, 1, 1000)
    # Very strict alpha — may not trigger
    result_strict = KSTest(alpha=0.001).compute(ref, cur)
    # Loose alpha — should trigger
    result_loose = KSTest(alpha=0.5).compute(ref, cur)
    assert result_loose.drift_detected


def test_to_dict(reference_continuous, current_no_drift):
    result = KSTest().compute(reference_continuous, current_no_drift)
    d = result.to_dict()
    assert "statistic" in d and "p_value" in d and "drift_detected" in d
