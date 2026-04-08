"""Window utilities for batch and sliding-window drift monitoring."""
from __future__ import annotations

from collections import deque

import pandas as pd


class BatchWindow:
    """
    Accumulates rows until the batch is full, then flushes.

    Usage::

        window = BatchWindow(size=500)
        for row in stream:
            batch = window.push(row)
            if batch is not None:
                report = monitor.detect(batch)
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._buffer: list[dict] = []

    def push(self, row: dict | pd.Series) -> pd.DataFrame | None:
        if isinstance(row, pd.Series):
            row = row.to_dict()
        self._buffer.append(row)
        if len(self._buffer) >= self.size:
            return self.flush()
        return None

    def flush(self) -> pd.DataFrame:
        df = pd.DataFrame(self._buffer)
        self._buffer = []
        return df

    def __len__(self) -> int:
        return len(self._buffer)


class SlidingWindow:
    """
    Maintains the last N rows as a sliding window.

    Usage::

        window = SlidingWindow(size=500)
        for row in stream:
            current_df = window.push(row)
            report = monitor.detect(current_df)
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._buffer: deque[dict] = deque(maxlen=size)

    def push(self, row: dict | pd.Series) -> pd.DataFrame:
        if isinstance(row, pd.Series):
            row = row.to_dict()
        self._buffer.append(row)
        return pd.DataFrame(list(self._buffer))

    def __len__(self) -> int:
        return len(self._buffer)
