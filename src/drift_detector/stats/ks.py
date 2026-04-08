"""Kolmogorov-Smirnov two-sample drift test."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .base import DriftTest, TestResult


class KSTest(DriftTest):
    """
    Two-sample Kolmogorov-Smirnov test for continuous features.

    Null hypothesis: reference and current come from the same distribution.
    Drift is detected when p_value < alpha.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def compute(self, reference: np.ndarray, current: np.ndarray) -> TestResult:
        ref = np.asarray(reference, dtype=float)
        cur = np.asarray(current, dtype=float)
        ref = ref[~np.isnan(ref)]
        cur = cur[~np.isnan(cur)]

        statistic, p_value = stats.ks_2samp(ref, cur)
        return TestResult(
            test_name="ks",
            statistic=float(statistic),
            p_value=float(p_value),
            drift_detected=p_value < self.alpha,
        )
