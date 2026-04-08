"""CLI entry point for drift-detector."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich import box

from .config import MonitorConfig
from .monitor import DriftMonitor
from .report import DriftReport, Severity

console = Console()

_SEVERITY_COLORS = {
    Severity.NONE: "green",
    Severity.WARNING: "yellow",
    Severity.CRITICAL: "red",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_dataframe(path: str):
    import pandas as pd

    p = Path(path)
    if not p.exists():
        raise click.ClickException(f"File not found: {path}")

    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    elif suffix == ".csv":
        return pd.read_csv(p)
    elif suffix in (".json", ".jsonl"):
        return pd.read_json(p)
    else:
        raise click.ClickException(f"Unsupported file format '{suffix}'. Use .parquet, .csv, or .json.")


def _print_report(report: DriftReport) -> None:
    severity_color = _SEVERITY_COLORS[report.severity]
    console.print(
        f"\n[bold]Overall severity:[/bold] [{severity_color}]{report.severity.value.upper()}[/{severity_color}]"
    )
    console.print(f"[dim]Generated at: {report.generated_at}[/dim]")

    if report.drifted_features:
        console.print(
            f"\n[bold]Drifted features ({len(report.drifted_features)}):[/bold] "
            + ", ".join(f"[{severity_color}]{f}[/{severity_color}]" for f in report.drifted_features)
        )
    else:
        console.print("\n[green]No feature drift detected.[/green]")

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Feature", style="cyan")
    table.add_column("Type")
    table.add_column("Severity")
    table.add_column("Tests")

    for fr in report.feature_results:
        color = _SEVERITY_COLORS[fr.severity]
        test_summary = "  ".join(
            f"{t.test_name}={'[red]DRIFT[/red]' if t.drift_detected else '[green]OK[/green]'}"
            f"({t.statistic:.4f})"
            for t in fr.tests
        )
        table.add_row(
            fr.feature,
            fr.dtype,
            f"[{color}]{fr.severity.value}[/{color}]",
            test_summary,
        )

    if report.prediction_result:
        pr = report.prediction_result
        color = _SEVERITY_COLORS[pr.severity]
        test_summary = "  ".join(
            f"{t.test_name}={'[red]DRIFT[/red]' if t.drift_detected else '[green]OK[/green]'}"
            f"({t.statistic:.4f})"
            for t in pr.tests
        )
        table.add_row(
            f"[bold]{pr.feature}[/bold] (prediction)",
            pr.dtype,
            f"[{color}]{pr.severity.value}[/{color}]",
            test_summary,
        )

    console.print(table)


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """Data drift detection for ML models."""


@cli.command()
@click.option("--reference", "-r", required=True, help="Reference data file (.parquet/.csv/.json)")
@click.option("--current", "-c", required=True, help="Current data file (.parquet/.csv/.json)")
@click.option("--config", "-cfg", default=None, help="Path to YAML config (optional)")
@click.option("--output", "-o", default=None, help="Save JSON report to this file")
@click.option("--prediction-col", "-p", default=None, help="Column name for model predictions")
@click.option("--exclude", "-e", multiple=True, help="Columns to exclude (repeatable)")
def run(reference, current, config, output, prediction_col, exclude):
    """Compare a current dataset against a reference dataset."""
    try:
        ref_df = _load_dataframe(reference)
        cur_df = _load_dataframe(current)
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(f"Failed to load data: {exc}") from exc

    cfg = MonitorConfig.from_yaml(config) if config else MonitorConfig.from_yaml()

    monitor = DriftMonitor(config=cfg)
    monitor.fit(ref_df, prediction_col=prediction_col, exclude_cols=list(exclude))

    report = monitor.detect(cur_df)
    _print_report(report)

    if output:
        Path(output).write_text(report.to_json())
        console.print(f"\n[dim]Report saved to {output}[/dim]")

    # Exit with non-zero code on critical drift so CI pipelines can catch it
    if report.severity == Severity.CRITICAL:
        sys.exit(2)
    elif report.severity == Severity.WARNING:
        sys.exit(1)


@cli.command()
@click.option("--reference", "-r", required=True, help="Reference data file")
@click.option("--data-dir", "-d", required=True, help="Directory of current data files (processed in sorted order)")
@click.option("--config", "-cfg", default=None, help="Path to YAML config")
@click.option("--output-dir", "-o", default=".", help="Directory for per-batch JSON reports")
@click.option("--prediction-col", "-p", default=None, help="Column name for model predictions")
def batch(reference, data_dir, config, output_dir, prediction_col):
    """Process a directory of data files as sequential batches."""
    try:
        ref_df = _load_dataframe(reference)
    except click.ClickException:
        raise

    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise click.ClickException(f"Not a directory: {data_dir}")

    files = sorted(data_path.glob("*.parquet")) + sorted(data_path.glob("*.csv"))
    if not files:
        raise click.ClickException(f"No .parquet or .csv files found in {data_dir}")

    cfg = MonitorConfig.from_yaml(config) if config else MonitorConfig.from_yaml()
    monitor = DriftMonitor(config=cfg)
    monitor.fit(ref_df, prediction_col=prediction_col)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    worst_severity = Severity.NONE
    for f in files:
        try:
            cur_df = _load_dataframe(str(f))
        except Exception as exc:
            console.print(f"[yellow]Skipping {f.name}: {exc}[/yellow]")
            continue

        report = monitor.detect(cur_df)
        console.print(f"\n[bold]{f.name}[/bold]")
        _print_report(report)

        out_file = out_path / f"{f.stem}_drift_report.json"
        out_file.write_text(report.to_json())

        if report.severity > worst_severity:
            worst_severity = report.severity

    console.print(f"\n[bold]Batch complete. Worst severity: {worst_severity.value.upper()}[/bold]")
    if worst_severity == Severity.CRITICAL:
        sys.exit(2)
    elif worst_severity == Severity.WARNING:
        sys.exit(1)


@cli.command()
@click.argument("report_file")
def summary(report_file):
    """Pretty-print an existing drift report JSON file."""
    p = Path(report_file)
    if not p.exists():
        raise click.ClickException(f"File not found: {report_file}")

    from .report import DriftReport, FeatureDriftResult, Severity
    from .stats.base import TestResult

    data = json.loads(p.read_text())

    # Reconstruct minimal DriftReport for display
    feature_results = []
    for fr in data.get("feature_results", []):
        tests = [
            TestResult(
                test_name=t["test_name"],
                statistic=t["statistic"],
                p_value=t["p_value"],
                drift_detected=t["drift_detected"],
                extra=t.get("extra", {}),
            )
            for t in fr["tests"]
        ]
        feature_results.append(
            FeatureDriftResult(
                feature=fr["feature"],
                dtype=fr["dtype"],
                severity=Severity(fr["severity"]),
                tests=tests,
                recommended_action=fr.get("recommended_action", ""),
            )
        )

    pred = data.get("prediction_drift")
    pred_result = None
    if pred:
        tests = [
            TestResult(
                test_name=t["test_name"],
                statistic=t["statistic"],
                p_value=t["p_value"],
                drift_detected=t["drift_detected"],
                extra=t.get("extra", {}),
            )
            for t in pred["tests"]
        ]
        pred_result = FeatureDriftResult(
            feature=pred["feature"],
            dtype=pred["dtype"],
            severity=Severity(pred["severity"]),
            tests=tests,
        )

    report = DriftReport(
        feature_results=feature_results,
        prediction_result=pred_result,
        generated_at=data.get("generated_at", ""),
    )
    _print_report(report)
