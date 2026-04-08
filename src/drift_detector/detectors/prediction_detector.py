"""Prediction drift detector (handles both regression and classification outputs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MonitorConfig
from ..report import FeatureDriftResult, severity_from_test_results
from ..stats import Chi2Test, KSTest, PSITest, WassersteinTest


class PredictionDetector:
    """
    Monitors model prediction distribution shift.

    - Regression (float predictions): KS + Wasserstein
    - Classification (string/int class labels): Chi2 + PSI
    """

    def __init__(
        self,
        prediction_col: str,
        reference: pd.Series,
        config: MonitorConfig,
        task: str = "auto",
    ) -> None:
        self.prediction_col = prediction_col
        self._reference = reference.dropna()
        self._task = task if task != "auto" else self._infer_task(reference)
        self._tests = self._build_tests(config)
        self._ref_arr = self._reference.to_numpy()
        for t in self._tests:
            if hasattr(t, "fit"):
                t.fit(self._ref_arr)

    def detect(self, current: pd.Series) -> FeatureDriftResult:
        cur_arr = current.dropna().to_numpy()
        results = [t.compute(self._ref_arr, cur_arr) for t in self._tests]
        severity = severity_from_test_results(results)
        dtype = "continuous" if self._task == "regression" else "categorical"
        return FeatureDriftResult(
            feature=self.prediction_col,
            dtype=dtype,
            severity=severity,
            tests=results,
        )

    def _infer_task(self, series: pd.Series) -> str:
        if pd.api.types.is_float_dtype(series):
            return "regression"
        return "classification"

    def _build_tests(self, config: MonitorConfig) -> list:
        if self._task == "regression":
            return [
                KSTest(alpha=config.ks_alpha),
                WassersteinTest(
                    warning_sigma=config.wasserstein_thresholds["warning"],
                    critical_sigma=config.wasserstein_thresholds["critical"],
                ),
            ]
        # classification
        return [
            Chi2Test(alpha=config.chi2_alpha),
            PSITest(
                n_bins=config.psi_bins,
                warning_threshold=config.psi_thresholds["warning"],
                critical_threshold=config.psi_thresholds["critical"],
            ),
        ]
