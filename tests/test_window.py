"""Tests for BatchWindow and SlidingWindow."""
import pandas as pd
from drift_detector.window import BatchWindow, SlidingWindow


def test_batch_window_flushes_at_size():
    window = BatchWindow(size=3)
    assert window.push({"a": 1}) is None
    assert window.push({"a": 2}) is None
    result = window.push({"a": 3})
    assert result is not None
    assert len(result) == 3
    assert len(window) == 0


def test_batch_window_manual_flush():
    window = BatchWindow(size=10)
    window.push({"a": 1})
    window.push({"a": 2})
    result = window.flush()
    assert len(result) == 2
    assert len(window) == 0


def test_sliding_window_max_size():
    window = SlidingWindow(size=3)
    window.push({"a": 1})
    window.push({"a": 2})
    window.push({"a": 3})
    df = window.push({"a": 4})  # oldest row dropped
    assert len(df) == 3
    assert list(df["a"]) == [2, 3, 4]


def test_sliding_window_series_input():
    window = SlidingWindow(size=5)
    row = pd.Series({"x": 10, "y": 20})
    df = window.push(row)
    assert "x" in df.columns
