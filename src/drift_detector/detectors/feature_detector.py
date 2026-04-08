"""Per-feature drift detection using pluggable statistical tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MonitorConfig
from ..report import FeatureDriftResult, Severity, severity_from_test_results
from ..stats import Chi2Test, JSTest, KSTest, PSITest, WassersteinTest
from ..stats.psi import CategoricalPSITest
from ..stats.base import DriftTest


def _is_continuous(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _build_tests_for_dtype(dtype_is_continuous: bool, config: MonitorConfig) -> list[DriftTest]:
    names = config.tests_continuous if dtype_is_continuous else config.tests_categorical
    tests: list[DriftTest] = []
    _builders = {
        "ks": lambda: KSTest(alpha=config.ks_alpha),
        "psi": lambda: (
            PSITest(
                n_bins=config.psi_bins,
                warning_threshold=config.psi_thresholds["warning"],
                critical_threshold=config.psi_thresholds["critical"],
            ) if dtype_is_continuous else
            CategoricalPSITest(
                warning_threshold=config.psi_thresholds["warning"],
                critical_threshold=config.psi_thresholds["critical"],
            )
        ),
        "wasserstein": lambda: WassersteinTest(
            warning_sigma=config.wasserstein_thresholds["warning"],
            critical_sigma=config.wasserstein_thresholds["critical"],
        ),
        "js": lambda: JSTest(
            warning_threshold=config.js_thresholds["warning"],
            critical_threshold=config.js_thresholds["critical"],
        ),
        "chi2": lambda: Chi2Test(alpha=config.chi2_alpha),
    }
    for name in names:
        if name in _builders:
            tests.append(_builders[name]())
    return tests


class FeatureDetector:
    """
    Wraps one feature's reference data and a list of DriftTest instances.
    Call detect() to compare a current sample against the reference.
    """

    def __init__(
        self,
        feature: str,
        reference: np.ndarray,
        tests: list[DriftTest],
        dtype: str,
    ) -> None:
        self.feature = feature
        self.dtype = dtype
        self._reference = reference
        self._tests = tests
        # Pre-fit tests that support it (PSI, Wasserstein, JS store bin edges / ref_std)
        for t in self._tests:
            if hasattr(t, "fit"):
                t.fit(reference)

    @classmethod
    def from_series(
        cls,
        feature: str,
        reference: pd.Series,
        config: MonitorConfig,
    ) -> "FeatureDetector":
        continuous = _is_continuous(reference)
        dtype = "continuous" if continuous else "categorical"
        ref_arr = reference.dropna().to_numpy()
        tests = _build_tests_for_dtype(continuous, config)
        return cls(feature=feature, reference=ref_arr, tests=tests, dtype=dtype)

    def detect(self, current: pd.Series) -> FeatureDriftResult:
        cur_arr = current.dropna().to_numpy()
        results = [t.compute(self._reference, cur_arr) for t in self._tests]
        severity = severity_from_test_results(results)
        return FeatureDriftResult(feature=self.feature, dtype=self.dtype, severity=severity, tests=results)
