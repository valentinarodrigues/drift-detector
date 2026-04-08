"""Integration tests for DriftMonitor."""
import pytest
from drift_detector import DriftMonitor, Severity


def test_no_drift_end_to_end(reference_df, current_df_no_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    report = monitor.detect(current_df_no_drift)
    # With no drift, overall severity should be none or warning at most
    assert report.severity in (Severity.NONE, Severity.WARNING)


def test_drift_end_to_end(reference_df, current_df_with_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    report = monitor.detect(current_df_with_drift)
    assert report.severity in (Severity.WARNING, Severity.CRITICAL)
    assert len(report.drifted_features) > 0


def test_prediction_col_tracked(reference_df, current_df_with_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df, prediction_col="score")
    report = monitor.detect(current_df_with_drift)
    assert report.prediction_result is not None
    assert report.prediction_result.feature == "score"


def test_report_json_serializable(reference_df, current_df_with_drift):
    import json
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    report = monitor.detect(current_df_with_drift)
    payload = json.loads(report.to_json())
    assert "severity" in payload
    assert "feature_results" in payload
    assert "drifted_features" in payload


def test_detect_before_fit_raises():
    import pandas as pd
    monitor = DriftMonitor()
    with pytest.raises(RuntimeError):
        monitor.detect(pd.DataFrame({"a": [1, 2]}))


def test_update_reference(reference_df, current_df_no_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    monitor.update_reference(current_df_no_drift)
    # After update, detectors should be rebuilt without error
    assert len(monitor._feature_detectors) > 0


def test_detect_batch(reference_df, current_df_no_drift, current_df_with_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    reports = monitor.detect_batch([current_df_no_drift, current_df_with_drift])
    assert len(reports) == 2


def test_exclude_cols(reference_df, current_df_no_drift):
    monitor = DriftMonitor()
    monitor.fit(reference_df, exclude_cols=["age", "income"])
    assert "age" not in monitor._feature_detectors
    assert "income" not in monitor._feature_detectors


def test_missing_col_in_current(reference_df):
    import pandas as pd
    monitor = DriftMonitor()
    monitor.fit(reference_df)
    # current is missing "region"
    cur = reference_df.drop(columns=["region"]).head(100)
    report = monitor.detect(cur)  # should not raise
    feature_names = [r.feature for r in report.feature_results]
    assert "region" not in feature_names
