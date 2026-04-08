"""Tests for DriftReport and Severity logic."""
from drift_detector.report import (
    DriftReport,
    FeatureDriftResult,
    Severity,
    severity_from_test_results,
)
from drift_detector.stats.base import TestResult


def _make_result(name, statistic, p_value, drift, extra=None):
    return TestResult(
        test_name=name,
        statistic=statistic,
        p_value=p_value,
        drift_detected=drift,
        extra=extra or {},
    )


def test_severity_ordering():
    assert Severity.NONE < Severity.WARNING
    assert Severity.WARNING < Severity.CRITICAL
    assert not (Severity.CRITICAL < Severity.WARNING)


def test_severity_from_ks_no_drift():
    results = [_make_result("ks", 0.05, 0.3, False)]
    assert severity_from_test_results(results) == Severity.NONE


def test_severity_from_ks_warning():
    results = [_make_result("ks", 0.12, 0.03, True)]
    assert severity_from_test_results(results) == Severity.WARNING


def test_severity_from_ks_critical():
    results = [_make_result("ks", 0.22, 0.005, True)]
    assert severity_from_test_results(results) == Severity.CRITICAL


def test_severity_from_psi_extra():
    results = [_make_result("psi", 0.25, None, True, extra={"severity": "critical"})]
    assert severity_from_test_results(results) == Severity.CRITICAL


def test_severity_worst_wins():
    results = [
        _make_result("ks", 0.05, 0.3, False),
        _make_result("psi", 0.25, None, True, extra={"severity": "critical"}),
    ]
    assert severity_from_test_results(results) == Severity.CRITICAL


def test_report_overall_severity():
    fr1 = FeatureDriftResult(
        feature="age", dtype="continuous", severity=Severity.WARNING,
        tests=[_make_result("ks", 0.12, 0.03, True)],
    )
    fr2 = FeatureDriftResult(
        feature="income", dtype="continuous", severity=Severity.NONE,
        tests=[_make_result("ks", 0.03, 0.6, False)],
    )
    report = DriftReport(feature_results=[fr1, fr2])
    assert report.severity == Severity.WARNING


def test_report_drifted_features():
    fr1 = FeatureDriftResult(
        feature="age", dtype="continuous", severity=Severity.CRITICAL,
        tests=[_make_result("ks", 0.3, 0.001, True)],
    )
    fr2 = FeatureDriftResult(
        feature="income", dtype="continuous", severity=Severity.NONE,
        tests=[_make_result("ks", 0.03, 0.6, False)],
    )
    report = DriftReport(feature_results=[fr1, fr2])
    assert report.drifted_features == ["age"]


def test_report_to_dict_schema():
    report = DriftReport(feature_results=[])
    d = report.to_dict()
    for key in ("generated_at", "severity", "feature_count", "drifted_features", "feature_results"):
        assert key in d
