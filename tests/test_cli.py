"""CLI tests using click's test runner."""
import json
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest
from click.testing import CliRunner

from drift_detector.cli import cli


@pytest.fixture
def data_files(tmp_path):
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({
        "age": rng.normal(35, 10, 500),
        "score": rng.normal(0.6, 0.1, 500),
        "region": rng.choice(["A", "B", "C"], size=500),
    })
    cur_ok = pd.DataFrame({
        "age": rng.normal(35, 10, 200),
        "score": rng.normal(0.6, 0.1, 200),
        "region": rng.choice(["A", "B", "C"], size=200),
    })
    cur_drift = pd.DataFrame({
        "age": rng.normal(60, 10, 200),
        "score": rng.normal(0.1, 0.1, 200),
        "region": rng.choice(["A", "B", "C"], size=200, p=[0.9, 0.05, 0.05]),
    })

    ref_path = tmp_path / "ref.csv"
    cur_ok_path = tmp_path / "cur_ok.csv"
    cur_drift_path = tmp_path / "cur_drift.csv"
    ref.to_csv(ref_path, index=False)
    cur_ok.to_csv(cur_ok_path, index=False)
    cur_drift.to_csv(cur_drift_path, index=False)
    return ref_path, cur_ok_path, cur_drift_path, tmp_path


def test_run_no_drift(data_files):
    ref_path, cur_ok_path, *_ = data_files
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "-r", str(ref_path), "-c", str(cur_ok_path)])
    assert result.exit_code in (0, 1)  # 0=none, 1=warning


def test_run_with_drift(data_files):
    ref_path, _, cur_drift_path, _ = data_files
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "-r", str(ref_path), "-c", str(cur_drift_path)])
    assert result.exit_code in (1, 2)  # warning or critical


def test_run_saves_json_output(data_files, tmp_path):
    ref_path, cur_ok_path, *_ = data_files
    out = tmp_path / "report.json"
    runner = CliRunner()
    runner.invoke(cli, ["run", "-r", str(ref_path), "-c", str(cur_ok_path), "-o", str(out)])
    assert out.exists()
    payload = json.loads(out.read_text())
    assert "severity" in payload


def test_summary_command(data_files, tmp_path):
    ref_path, cur_ok_path, *_ = data_files
    out = tmp_path / "report.json"
    runner = CliRunner()
    runner.invoke(cli, ["run", "-r", str(ref_path), "-c", str(cur_ok_path), "-o", str(out)])
    result = runner.invoke(cli, ["summary", str(out)])
    assert result.exit_code == 0


def test_run_missing_reference(tmp_path):
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "-r", str(tmp_path / "nope.csv"), "-c", str(tmp_path / "nope.csv")])
    assert result.exit_code != 0
