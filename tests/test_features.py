"""
Unit tests for technical indicator mathematical correctness.
"""

import numpy as np
import pandas as pd
import pytest
from src.features.indicators import TechnicalIndicators


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Create reproducible synthetic OHLCV time-series."""
    np.random.seed(42)
    n = 250
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    returns = np.random.normal(0.0005, 0.015, n)
    price = 100.0 * np.exp(np.cumsum(returns))

    high = price * (1.0 + np.abs(np.random.normal(0.005, 0.005, n)))
    low = price * (1.0 - np.abs(np.random.normal(0.005, 0.005, n)))
    open_p = low + (high - low) * np.random.uniform(0.2, 0.8, n)
    volume = np.random.randint(1_000_000, 10_000_000, n)

    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": price, "Volume": volume},
        index=dates,
    )


def test_rsi_bounds_and_calculation(sample_ohlcv_data):
    rsi = TechnicalIndicators.calculate_rsi(sample_ohlcv_data["Close"], period=14)
    valid_rsi = rsi.dropna()

    assert len(valid_rsi) > 0
    assert (valid_rsi >= 0.0).all()
    assert (valid_rsi <= 100.0).all()


def test_macd_columns_and_shapes(sample_ohlcv_data):
    macd_df = TechnicalIndicators.calculate_macd(sample_ohlcv_data["Close"], 12, 26, 9)

    assert set(macd_df.columns) == {"MACD", "MACD_Signal", "MACD_Hist"}
    assert len(macd_df) == len(sample_ohlcv_data)
    # Check relationship MACD_Hist = MACD - MACD_Signal
    diff = np.abs(macd_df["MACD"] - macd_df["MACD_Signal"] - macd_df["MACD_Hist"])
    assert (diff.dropna() < 1e-6).all()


def test_bollinger_bands_geometry(sample_ohlcv_data):
    bb = TechnicalIndicators.calculate_bollinger_bands(sample_ohlcv_data["Close"], 20, 2.0)
    valid_bb = bb.dropna()

    assert (valid_bb["BB_Upper"] >= valid_bb["BB_Mid"]).all()
    assert (valid_bb["BB_Mid"] >= valid_bb["BB_Lower"]).all()
    assert (valid_bb["BB_Width"] >= 0.0).all()


def test_atr_positive(sample_ohlcv_data):
    atr = TechnicalIndicators.calculate_atr(sample_ohlcv_data, 14).dropna()
    assert (atr > 0.0).all()


def test_generate_feature_set(sample_ohlcv_data):
    feat_df = TechnicalIndicators.generate_feature_set(sample_ohlcv_data)

    assert not feat_df.isnull().any().any()
    assert "Target_Close" in feat_df.columns
    assert "Target_Return" in feat_df.columns
    assert len(feat_df) < len(sample_ohlcv_data)  # drops NaN lookback rows
