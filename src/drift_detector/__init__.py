"""drift_detector — production-quality data drift detection for ML models."""

from .config import MonitorConfig
from .monitor import DriftMonitor
from .report import DriftReport, FeatureDriftResult, Severity
from .stats import Chi2Test, JSTest, KSTest, PSITest, TestResult, WassersteinTest
from .window import BatchWindow, SlidingWindow

__all__ = [
    "DriftMonitor",
    "MonitorConfig",
    "DriftReport",
    "FeatureDriftResult",
    "Severity",
    "KSTest",
    "PSITest",
    "Chi2Test",
    "JSTest",
    "WassersteinTest",
    "TestResult",
    "BatchWindow",
    "SlidingWindow",
]
