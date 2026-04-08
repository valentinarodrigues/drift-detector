"""Jensen-Shannon divergence drift test."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon

from .base import DriftTest, TestResult

JS_WARNING = 0.10
JS_CRITICAL = 0.20


class JSTest(DriftTest):
    """
    Jensen-Shannon divergence for continuous features.

    JS divergence is symmetric, bounded in [0, 1], and well-suited for
    small samples where KS loses power. Bin edges are derived from the
    reference distribution.

    No p-value — uses threshold-based detection.
    """

    def __init__(
        self,
        n_bins: int = 20,
        warning_threshold: float = JS_WARNING,
        critical_threshold: float = JS_CRITICAL,
        bin_edges: np.ndarray | None = None,
    ) -> None:
        self.n_bins = n_bins
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self._bin_edges: np.ndarray | None = bin_edges

    def fit(self, reference: np.ndarray) -> None:
        ref = np.asarray(reference, dtype=float)
        ref = ref[~np.isnan(ref)]
        self._bin_edges = self._compute_bin_edges(ref)

    def compute(self, reference: np.ndarray, current: np.ndarray) -> TestResult:
        ref = np.asarray(reference, dtype=float)
        cur = np.asarray(current, dtype=float)
        ref = ref[~np.isnan(ref)]
        cur = cur[~np.isnan(cur)]

        if self._bin_edges is None:
            self._bin_edges = self._compute_bin_edges(ref)

        edges = self._bin_edges
        ref_hist, _ = np.histogram(ref, bins=edges, density=True)
        cur_hist, _ = np.histogram(cur, bins=edges, density=True)

        # jensenshannon expects probability distributions (sums to 1)
        ref_prob = ref_hist / (ref_hist.sum() + 1e-12)
        cur_prob = cur_hist / (cur_hist.sum() + 1e-12)

        js_dist = float(jensenshannon(ref_prob, cur_prob))  # [0, 1]

        return TestResult(
            test_name="js",
            statistic=js_dist,
            p_value=None,
            drift_detected=js_dist >= self.warning_threshold,
            extra={
                "bins": self.n_bins,
                "severity": "critical" if js_dist >= self.critical_threshold else
                            "warning" if js_dist >= self.warning_threshold else "none",
            },
        )

    def _compute_bin_edges(self, ref: np.ndarray) -> np.ndarray:
        edges = np.linspace(ref.min(), ref.max(), self.n_bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        return edges
