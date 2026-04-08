"""DriftMonitor — top-level orchestration class."""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from .config import MonitorConfig
from .detectors.feature_detector import FeatureDetector
from .detectors.prediction_detector import PredictionDetector
from .report import DriftReport


class DriftMonitor:
    """
    Monitors data drift across all features and (optionally) model predictions.

    Typical usage::

        monitor = DriftMonitor()
        monitor.fit(train_df, prediction_col="score")
        report = monitor.detect(production_df)
        print(report.to_json())
    """

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or MonitorConfig.from_yaml()
        self._feature_detectors: dict[str, FeatureDetector] = {}
        self._prediction_detector: PredictionDetector | None = None
        self._reference: pd.DataFrame | None = None
        self._prediction_col: str | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def fit(
        self,
        reference: pd.DataFrame,
        prediction_col: str | None = None,
        exclude_cols: list[str] | None = None,
        prediction_task: str = "auto",
    ) -> "DriftMonitor":
        """
        Fit the monitor on reference (training/baseline) data.

        Args:
            reference:      Baseline DataFrame.
            prediction_col: Column name holding model outputs (optional).
            exclude_cols:   Columns to skip (e.g. IDs, timestamps).
            prediction_task: "auto" | "regression" | "classification"
        """
        self._reference = reference.copy()
        self._prediction_col = prediction_col
        skip = set(exclude_cols or [])
        if prediction_col:
            skip.add(prediction_col)

        self._feature_detectors = {}
        for col in reference.columns:
            if col in skip:
                continue
            try:
                self._feature_detectors[col] = FeatureDetector.from_series(
                    feature=col,
                    reference=reference[col],
                    config=self.config,
                )
            except Exception as exc:
                # Skip columns that can't be processed (e.g. all-null)
                import warnings
                warnings.warn(f"Skipping column '{col}': {exc}")

        if prediction_col and prediction_col in reference.columns:
            self._prediction_detector = PredictionDetector(
                prediction_col=prediction_col,
                reference=reference[prediction_col],
                config=self.config,
                task=prediction_task,
            )

        return self

    def update_reference(self, new_reference: pd.DataFrame, prediction_col: str | None = None) -> None:
        """Replace the reference distribution (resets all bin edges and statistics)."""
        self.fit(
            new_reference,
            prediction_col=prediction_col or self._prediction_col,
        )

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, current: pd.DataFrame) -> DriftReport:
        """
        Compare current data against the fitted reference.

        Returns a DriftReport with per-feature results and an overall severity.
        """
        if not self._feature_detectors:
            raise RuntimeError("Call fit() before detect().")

        feature_results = []
        for col, detector in self._feature_detectors.items():
            if col not in current.columns:
                continue
            result = detector.detect(current[col])
            feature_results.append(result)

        prediction_result = None
        if self._prediction_detector and self._prediction_col in current.columns:
            prediction_result = self._prediction_detector.detect(current[self._prediction_col])

        return DriftReport(
            feature_results=feature_results,
            prediction_result=prediction_result,
        )

    def detect_batch(self, batches: Iterable[pd.DataFrame]) -> list[DriftReport]:
        """Run detect() on each batch and return one DriftReport per batch."""
        return [self.detect(batch) for batch in batches]
