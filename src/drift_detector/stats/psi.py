"""Population Stability Index (PSI) drift test."""
from __future__ import annotations

import numpy as np

from .base import DriftTest, TestResult

_EPSILON = 1e-4
PSI_WARNING = 0.10
PSI_CRITICAL = 0.20


class CategoricalPSITest:
    """
    PSI computed on category frequency distributions (no binning needed).
    Works on string or integer categorical arrays.
    """

    def __init__(
        self,
        warning_threshold: float = PSI_WARNING,
        critical_threshold: float = PSI_CRITICAL,
    ) -> None:
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self._ref_freqs: "dict | None" = None

    def fit(self, reference: "np.ndarray") -> None:
        import numpy as np
        cats, counts = np.unique(reference, return_counts=True)
        self._ref_freqs = dict(zip(cats.tolist(), (counts / counts.sum()).tolist()))

    def compute(self, reference: "np.ndarray", current: "np.ndarray") -> "TestResult":
        import numpy as np
        from .base import TestResult

        ref_cats, ref_counts = np.unique(reference, return_counts=True)
        cur_cats, cur_counts = np.unique(current, return_counts=True)

        all_cats = np.union1d(ref_cats, cur_cats).tolist()
        ref_map = dict(zip(ref_cats.tolist(), (ref_counts / ref_counts.sum()).tolist()))
        cur_map = dict(zip(cur_cats.tolist(), (cur_counts / cur_counts.sum()).tolist()))

        ref_pct = np.array([ref_map.get(c, _EPSILON) for c in all_cats])
        cur_pct = np.array([cur_map.get(c, _EPSILON) for c in all_cats])

        ref_pct = np.where(ref_pct == 0, _EPSILON, ref_pct)
        cur_pct = np.where(cur_pct == 0, _EPSILON, cur_pct)

        bin_contributions = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
        psi = float(bin_contributions.sum())

        return TestResult(
            test_name="psi",
            statistic=psi,
            p_value=None,
            drift_detected=psi >= self.warning_threshold,
            extra={
                "categories": all_cats,
                "bin_contributions": bin_contributions.tolist(),
                "severity": "critical" if psi >= self.critical_threshold else
                            "warning" if psi >= self.warning_threshold else "none",
            },
        )


class PSITest(DriftTest):
    """
    Population Stability Index for continuous and categorical features.

    PSI < 0.10  → no significant drift
    PSI < 0.20  → moderate drift (warning)
    PSI >= 0.20 → significant drift (critical)

    Bin edges are derived from the reference distribution on first compute()
    call or can be supplied explicitly.
    """

    def __init__(
        self,
        n_bins: int = 10,
        warning_threshold: float = PSI_WARNING,
        critical_threshold: float = PSI_CRITICAL,
        bin_edges: np.ndarray | None = None,
    ) -> None:
        self.n_bins = n_bins
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self._bin_edges: np.ndarray | None = bin_edges

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def bin_edges(self) -> np.ndarray | None:
        return self._bin_edges

    def fit(self, reference: np.ndarray) -> None:
        """Pre-compute bin edges from the reference distribution."""
        ref = np.asarray(reference, dtype=float)
        ref = ref[~np.isnan(ref)]
        self._bin_edges = self._compute_bin_edges(ref)

    # ------------------------------------------------------------------
    # DriftTest interface
    # ------------------------------------------------------------------

    def compute(self, reference: np.ndarray, current: np.ndarray) -> TestResult:
        ref = np.asarray(reference, dtype=float)
        cur = np.asarray(current, dtype=float)
        ref = ref[~np.isnan(ref)]
        cur = cur[~np.isnan(cur)]

        if self._bin_edges is None:
            self._bin_edges = self._compute_bin_edges(ref)

        edges = self._bin_edges
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

        ref_pct = ref_counts / ref_counts.sum()
        cur_pct = cur_counts / cur_counts.sum()

        # Avoid log(0) / division-by-zero
        ref_pct = np.where(ref_pct == 0, _EPSILON, ref_pct)
        cur_pct = np.where(cur_pct == 0, _EPSILON, cur_pct)

        bin_contributions = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
        psi = float(bin_contributions.sum())

        return TestResult(
            test_name="psi",
            statistic=psi,
            p_value=None,
            drift_detected=psi >= self.warning_threshold,
            extra={
                "bins": self.n_bins,
                "bin_edges": edges.tolist(),
                "bin_contributions": bin_contributions.tolist(),
                "severity": "critical" if psi >= self.critical_threshold else
                            "warning" if psi >= self.warning_threshold else "none",
            },
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute_bin_edges(self, ref: np.ndarray) -> np.ndarray:
        quantiles = np.linspace(0, 100, self.n_bins + 1)
        edges = np.unique(np.percentile(ref, quantiles))
        # Ensure we always have at least 2 edges for a valid histogram
        if len(edges) < 2:
            edges = np.array([ref.min() - 1e-9, ref.max() + 1e-9])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
        return edges
