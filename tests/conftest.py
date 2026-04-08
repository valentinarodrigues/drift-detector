"""Shared test fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


RNG = np.random.default_rng(42)


@pytest.fixture
def reference_continuous():
    """1000-sample Gaussian reference distribution."""
    return RNG.normal(loc=0.0, scale=1.0, size=1000)


@pytest.fixture
def current_no_drift(reference_continuous):
    """Current sample from the same distribution — should not trigger drift."""
    rng = np.random.default_rng(99)
    return rng.normal(loc=0.0, scale=1.0, size=500)


@pytest.fixture
def current_with_drift():
    """Current sample with significant mean shift."""
    rng = np.random.default_rng(7)
    return rng.normal(loc=3.0, scale=1.0, size=500)


@pytest.fixture
def reference_categorical():
    return np.array(["A"] * 500 + ["B"] * 300 + ["C"] * 200)


@pytest.fixture
def current_categorical_no_drift():
    rng = np.random.default_rng(99)
    return rng.choice(["A", "B", "C"], size=300, p=[0.5, 0.3, 0.2])


@pytest.fixture
def current_categorical_drift():
    """Heavily skewed — mostly C now."""
    rng = np.random.default_rng(7)
    return rng.choice(["A", "B", "C"], size=300, p=[0.1, 0.1, 0.8])


@pytest.fixture
def reference_df():
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "age": rng.normal(35, 10, 1000),
        "income": rng.normal(50000, 15000, 1000),
        "region": rng.choice(["north", "south", "east", "west"], size=1000, p=[0.3, 0.3, 0.2, 0.2]),
        "score": rng.normal(0.6, 0.15, 1000),
    })


@pytest.fixture
def current_df_no_drift(reference_df):
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "age": rng.normal(35, 10, 300),
        "income": rng.normal(50000, 15000, 300),
        "region": rng.choice(["north", "south", "east", "west"], size=300, p=[0.3, 0.3, 0.2, 0.2]),
        "score": rng.normal(0.6, 0.15, 300),
    })


@pytest.fixture
def current_df_with_drift():
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "age": rng.normal(50, 10, 300),          # mean shifted 15 years
        "income": rng.normal(50000, 15000, 300),  # unchanged
        "region": rng.choice(["north", "south", "east", "west"], size=300, p=[0.05, 0.05, 0.05, 0.85]),  # shifted
        "score": rng.normal(0.3, 0.15, 300),      # score shifted down
    })
