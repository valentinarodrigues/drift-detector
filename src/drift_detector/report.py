"""Drift report data structures and severity logic."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .stats.base import TestResult


class Severity(str, Enum):
    NONE = "none"
    WARNING = "warning"
    CRITICAL = "critical"

    def __lt__(self, other: "Severity") -> bool:
        order = {Severity.NONE: 0, Severity.WARNING: 1, Severity.CRITICAL: 2}
        return order[self] < order[other]

    def __gt__(self, other: "Severity") -> bool:
        order = {Severity.NONE: 0, Severity.WARNING: 1, Severity.CRITICAL: 2}
        return order[self] > order[other]

    def __le__(self, other: "Severity") -> bool:
        return self == other or self < other

    def __ge__(self, other: "Severity") -> bool:
        return self == other or self > other


def severity_from_test_results(results: list[TestResult]) -> Severity:
    """
    Derive the worst-case severity from a list of test results.

    Rules:
    - PSI / Wasserstein / JS carry explicit severity in extra["severity"]
    - KS / Chi2 use p_value thresholds: p < 0.01 → critical, p < 0.05 → warning
    """
    worst = Severity.NONE
    for r in results:
        if "severity" in r.extra:
            s = Severity(r.extra["severity"])
        elif r.p_value is not None:
            if r.p_value < 0.01:
                s = Severity.CRITICAL
            elif r.p_value < 0.05:
                s = Severity.WARNING
            else:
                s = Severity.NONE
        else:
            s = Severity.WARNING if r.drift_detected else Severity.NONE

        if s > worst:
            worst = s
    return worst


_RECOMMENDED_ACTIONS = {
    Severity.NONE: "No action required.",
    Severity.WARNING: (
        "Moderate drift detected. Monitor closely; consider retraining if trend continues."
    ),
    Severity.CRITICAL: (
        "Significant drift detected. Investigate root cause immediately; retraining likely required."
    ),
}


@dataclass
class FeatureDriftResult:
    feature: str
    dtype: str  # "continuous" | "categorical"
    severity: Severity
    tests: list[TestResult]
    recommended_action: str = ""

    def __post_init__(self) -> None:
        if not self.recommended_action:
            self.recommended_action = _RECOMMENDED_ACTIONS[self.severity]

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "dtype": self.dtype,
            "severity": self.severity.value,
            "tests": [t.to_dict() for t in self.tests],
            "recommended_action": self.recommended_action,
        }


@dataclass
class DriftReport:
    feature_results: list[FeatureDriftResult] = field(default_factory=list)
    prediction_result: FeatureDriftResult | None = None
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def severity(self) -> Severity:
        all_results = list(self.feature_results)
        if self.prediction_result:
            all_results.append(self.prediction_result)
        if not all_results:
            return Severity.NONE
        return max((r.severity for r in all_results), key=lambda s: {Severity.NONE: 0, Severity.WARNING: 1, Severity.CRITICAL: 2}[s])

    @property
    def drifted_features(self) -> list[str]:
        return [r.feature for r in self.feature_results if r.severity != Severity.NONE]

    def to_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "severity": self.severity.value,
            "feature_count": len(self.feature_results),
            "drifted_features": self.drifted_features,
            "prediction_drift": self.prediction_result.to_dict() if self.prediction_result else None,
            "feature_results": [r.to_dict() for r in self.feature_results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
