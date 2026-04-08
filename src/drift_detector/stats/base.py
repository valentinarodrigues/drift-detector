"""Abstract base for all drift statistical tests."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class TestResult:
    test_name: str
    statistic: float
    p_value: "float | None"  # None for distance-only tests (Wasserstein, JS)
    drift_detected: bool
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "statistic": round(float(self.statistic), 6),
            "p_value": round(float(self.p_value), 6) if self.p_value is not None else None,
            "drift_detected": bool(self.drift_detected),
            "extra": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in self.extra.items()},
        }


class DriftTest(ABC):
    """All statistical drift tests implement this interface."""

    @abstractmethod
    def compute(self, reference: "np.ndarray", current: "np.ndarray") -> TestResult:
        """Compare reference vs current distribution and return a TestResult."""
