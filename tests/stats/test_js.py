from drift_detector.stats.js_divergence import JSTest


def test_no_drift(reference_continuous, current_no_drift):
    test = JSTest()
    result = test.compute(reference_continuous, current_no_drift)
    assert result.test_name == "js"
    assert not result.drift_detected


def test_drift_detected(reference_continuous, current_with_drift):
    test = JSTest()
    result = test.compute(reference_continuous, current_with_drift)
    assert result.drift_detected


def test_bounded(reference_continuous, current_with_drift):
    result = JSTest().compute(reference_continuous, current_with_drift)
    assert 0.0 <= result.statistic <= 1.0


def test_extra_fields(reference_continuous, current_no_drift):
    result = JSTest().compute(reference_continuous, current_no_drift)
    assert "bins" in result.extra
    assert "severity" in result.extra
