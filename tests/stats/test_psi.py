import numpy as np
import pytest
from drift_detector.stats.psi import PSITest, PSI_WARNING, PSI_CRITICAL


def test_no_drift(reference_continuous, current_no_drift):
    test = PSITest()
    result = test.compute(reference_continuous, current_no_drift)
    assert result.test_name == "psi"
    assert result.p_value is None
    assert result.statistic < PSI_WARNING


def test_drift_detected(reference_continuous, current_with_drift):
    test = PSITest()
    result = test.compute(reference_continuous, current_with_drift)
    assert result.drift_detected
    assert result.statistic >= PSI_WARNING


def test_fit_reuses_bin_edges(reference_continuous, current_no_drift):
    test = PSITest()
    test.fit(reference_continuous)
    edges_before = test.bin_edges.copy()
    test.compute(reference_continuous, current_no_drift)
    np.testing.assert_array_equal(test.bin_edges, edges_before)


def test_extra_fields(reference_continuous, current_no_drift):
    result = PSITest().compute(reference_continuous, current_no_drift)
    assert "bin_contributions" in result.extra
    assert "severity" in result.extra
    assert result.extra["severity"] in ("none", "warning", "critical")


def test_zero_bins_no_nan(reference_continuous):
    """PSI should not produce NaN even if current has unseen region."""
    cur = np.ones(200) * 999.0  # all in one extreme bin
    result = PSITest().compute(reference_continuous, cur)
    assert not np.isnan(result.statistic)
