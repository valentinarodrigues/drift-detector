"""Chi-squared goodness-of-fit test for categorical features."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .base import DriftTest, TestResult

_LOW_POWER_MIN_EXPECTED = 5


class Chi2Test(DriftTest):
    """
    Chi-squared test comparing category frequency distributions.

    Null hypothesis: reference and current share the same category proportions.
    Drift is detected when p_value < alpha.

    When expected cell counts are too small (< 5), a low_power flag is set
    in TestResult.extra.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def compute(self, reference: np.ndarray, current: np.ndarray) -> TestResult:
        ref = np.asarray(reference)
        cur = np.asarray(current)

        # Build a joint set of categories
        categories = np.union1d(np.unique(ref), np.unique(cur))

        ref_counts = np.array([np.sum(ref == c) for c in categories], dtype=float)
        cur_counts = np.array([np.sum(cur == c) for c in categories], dtype=float)

        # Scale current counts to match reference total for chi2 expected values
        if cur_counts.sum() == 0 or ref_counts.sum() == 0:
            return TestResult(
                test_name="chi2",
                statistic=0.0,
                p_value=1.0,
                drift_detected=False,
                extra={"error": "empty array"},
            )

        # Build contingency table: rows = ref/cur, cols = categories
        contingency = np.array([ref_counts, cur_counts])
        chi2_stat, p_value, _, expected = stats.chi2_contingency(contingency)

        low_power = bool(np.any(expected < _LOW_POWER_MIN_EXPECTED))

        return TestResult(
            test_name="chi2",
            statistic=float(chi2_stat),
            p_value=float(p_value),
            drift_detected=p_value < self.alpha,
            extra={
                "categories": [str(c) for c in categories],
                "low_power": low_power,
            },
        )
