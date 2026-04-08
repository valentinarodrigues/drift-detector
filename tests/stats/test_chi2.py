from drift_detector.stats.chi2 import Chi2Test


def test_no_drift(reference_categorical, current_categorical_no_drift):
    result = Chi2Test().compute(reference_categorical, current_categorical_no_drift)
    assert result.test_name == "chi2"
    assert not result.drift_detected


def test_drift_detected(reference_categorical, current_categorical_drift):
    result = Chi2Test().compute(reference_categorical, current_categorical_drift)
    assert result.drift_detected


def test_new_category_in_current(reference_categorical):
    import numpy as np
    cur = np.array(["A"] * 100 + ["D"] * 100)  # D is new
    result = Chi2Test().compute(reference_categorical, cur)
    assert result.test_name == "chi2"
    # D contributes to chi2 but test should not error
    assert result.statistic >= 0


def test_extra_categories(reference_categorical, current_categorical_no_drift):
    result = Chi2Test().compute(reference_categorical, current_categorical_no_drift)
    assert "categories" in result.extra
    assert "low_power" in result.extra
