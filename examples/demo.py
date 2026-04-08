"""
Quick demo: detect drift on synthetic loan application data.

Run with:
    python examples/demo.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rich.console import Console

from drift_detector import DriftMonitor, MonitorConfig, Severity

console = Console()
rng = np.random.default_rng(42)


def make_reference(n: int = 2000) -> pd.DataFrame:
    return pd.DataFrame({
        "age": rng.normal(35, 10, n).clip(18, 80),
        "income": rng.normal(55_000, 20_000, n).clip(0),
        "credit_score": rng.normal(680, 80, n).clip(300, 850),
        "loan_amount": rng.normal(15_000, 8_000, n).clip(1_000),
        "employment": rng.choice(["employed", "self_employed", "unemployed"], n, p=[0.7, 0.2, 0.1]),
        "default_prob": rng.beta(2, 8, n),  # model output
    })


def make_current_no_drift(n: int = 500) -> pd.DataFrame:
    rng2 = np.random.default_rng(99)
    return pd.DataFrame({
        "age": rng2.normal(35, 10, n).clip(18, 80),
        "income": rng2.normal(55_000, 20_000, n).clip(0),
        "credit_score": rng2.normal(680, 80, n).clip(300, 850),
        "loan_amount": rng2.normal(15_000, 8_000, n).clip(1_000),
        "employment": rng2.choice(["employed", "self_employed", "unemployed"], n, p=[0.7, 0.2, 0.1]),
        "default_prob": rng2.beta(2, 8, n),
    })


def make_current_with_drift(n: int = 500) -> pd.DataFrame:
    """Simulate economic downturn: older, lower income, worse credit, more unemployment."""
    rng3 = np.random.default_rng(7)
    return pd.DataFrame({
        "age": rng3.normal(48, 12, n).clip(18, 80),            # older borrowers
        "income": rng3.normal(38_000, 18_000, n).clip(0),      # lower income
        "credit_score": rng3.normal(610, 90, n).clip(300, 850), # worse credit
        "loan_amount": rng3.normal(22_000, 10_000, n).clip(1_000),  # bigger loans
        "employment": rng3.choice(["employed", "self_employed", "unemployed"], n, p=[0.45, 0.15, 0.40]),  # more unemployed
        "default_prob": rng3.beta(5, 3, n),                    # much higher default probability
    })


def main():
    ref = make_reference()
    cur_ok = make_current_no_drift()
    cur_drift = make_current_with_drift()

    config = MonitorConfig.from_yaml()
    monitor = DriftMonitor(config=config)
    monitor.fit(ref, prediction_col="default_prob")

    console.rule("[bold]Scenario 1: Stable production data (no drift expected)")
    report_ok = monitor.detect(cur_ok)
    console.print(f"Overall severity: [{'green' if report_ok.severity == Severity.NONE else 'yellow'}]{report_ok.severity.value}[/]")
    console.print(f"Drifted features: {report_ok.drifted_features or 'none'}\n")

    console.rule("[bold]Scenario 2: Economic downturn data (drift expected)")
    report_drift = monitor.detect(cur_drift)
    color = "red" if report_drift.severity == Severity.CRITICAL else "yellow"
    console.print(f"Overall severity: [{color}]{report_drift.severity.value}[/]")
    console.print(f"Drifted features: {report_drift.drifted_features}\n")

    for fr in report_drift.feature_results:
        if fr.severity != Severity.NONE:
            console.print(f"  [cyan]{fr.feature}[/cyan] → {fr.severity.value}: {fr.recommended_action}")

    console.print("\n[dim]Full JSON report:[/dim]")
    console.print_json(report_drift.to_json())


if __name__ == "__main__":
    main()
