"""Wasserstein (Earth Mover's) distance drift test."""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

from .base import DriftTest, TestResult

WASSERSTEIN_WARNING_SIGMA = 0.10
WASSERSTEIN_CRITICAL_SIGMA = 0.30


class WassersteinTest(DriftTest):
    """
    Wasserstein distance (1D) normalized by the reference standard deviation.

    This makes the threshold feature-agnostic (e.g. 0.1σ warning, 0.3σ critical).
    No p-value — uses threshold-based detection.
    """

    def __init__(
        self,
        warning_sigma: float = WASSERSTEIN_WARNING_SIGMA,
        critical_sigma: float = WASSERSTEIN_CRITICAL_SIGMA,
    ) -> None:
        self.warning_sigma = warning_sigma
        self.critical_sigma = critical_sigma
        self._ref_std: float | None = None

    def fit(self, reference: np.ndarray) -> None:
        ref = np.asarray(reference, dtype=float)
        self._ref_std = float(np.nanstd(ref))

    def compute(self, reference: np.ndarray, current: np.ndarray) -> TestResult:
        ref = np.asarray(reference, dtype=float)
        cur = np.asarray(current, dtype=float)
        ref = ref[~np.isnan(ref)]
        cur = cur[~np.isnan(cur)]

        raw_distance = float(wasserstein_distance(ref, cur))

        ref_std = self._ref_std if self._ref_std is not None else float(np.std(ref))

        if ref_std > 0:
            normalized = raw_distance / ref_std
        else:
            normalized = raw_distance  # fallback: use raw distance

        drift_detected = normalized >= self.warning_sigma

        return TestResult(
            test_name="wasserstein",
            statistic=normalized,
            p_value=None,
            drift_detected=drift_detected,
            extra={
                "raw_distance": raw_distance,
                "ref_std": ref_std,
                "severity": "critical" if normalized >= self.critical_sigma else
                            "warning" if normalized >= self.warning_sigma else "none",
            },
        )
