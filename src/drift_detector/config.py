"""Configuration dataclass for DriftMonitor."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "default.yaml"


@dataclass
class MonitorConfig:
    psi_bins: int = 10
    psi_thresholds: dict = field(default_factory=lambda: {"warning": 0.10, "critical": 0.20})
    ks_alpha: float = 0.05
    chi2_alpha: float = 0.05
    wasserstein_thresholds: dict = field(
        default_factory=lambda: {"warning": 0.1, "critical": 0.3}
    )
    js_thresholds: dict = field(default_factory=lambda: {"warning": 0.10, "critical": 0.20})
    tests_continuous: list[str] = field(
        default_factory=lambda: ["ks", "psi", "wasserstein", "js"]
    )
    tests_categorical: list[str] = field(default_factory=lambda: ["chi2", "psi"])
    window_size: int = 1000

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "MonitorConfig":
        yaml_path = Path(path) if path else _DEFAULT_CONFIG_PATH
        if not yaml_path.exists():
            return cls()
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, data: dict) -> "MonitorConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
