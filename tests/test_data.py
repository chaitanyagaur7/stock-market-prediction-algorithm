"""
Unit tests for data preprocessing and leak-free sequence generation.
"""

import numpy as np
import pandas as pd
import pytest
from src.data.preprocessor import TimeSeriesPreprocessor
from src.features.indicators import TechnicalIndicators


@pytest.fixture
def feature_enriched_data() -> pd.DataFrame:
    np.random.seed(123)
    n = 200
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    price = 50.0 + np.cumsum(np.random.normal(0.05, 1.0, n))
    raw_df = pd.DataFrame(
        {
            "Open": price - 0.2,
            "High": price + 0.8,
            "Low": price - 0.9,
            "Close": price,
            "Volume": np.random.randint(1_000_000, 5_000_000, n),
        },
        index=dates,
    )
    return TechnicalIndicators.generate_feature_set(raw_df)


def test_time_series_preprocessor_shapes(feature_enriched_data):
    lookback = 15
    test_size = 0.2
    preprocessor = TimeSeriesPreprocessor(lookback_window=lookback, test_size=test_size)

    (
        X_train_seq, X_test_seq,
        X_train_tab, X_test_tab,
        y_train, y_test,
        train_dates, test_dates
    ) = preprocessor.prepare_data(feature_enriched_data)

    # Validate 3D Sequence Shapes for LSTM
    assert X_train_seq.ndim == 3
    assert X_train_seq.shape[1] == lookback
    assert X_train_seq.shape[2] == len(preprocessor.feature_names)
    assert len(X_train_seq) == len(y_train)

    # Validate 2D Tabular Shapes for SVR/Ridge
    assert X_train_tab.ndim == 2
    assert X_train_tab.shape[1] == len(preprocessor.feature_names)
    assert len(X_train_tab) == len(y_train)

    # Validate Test Alignments
    assert len(X_test_seq) == len(y_test)
    assert len(X_test_tab) == len(y_test)
    assert len(test_dates) == len(y_test)


def test_inverse_transform_target(feature_enriched_data):
    preprocessor = TimeSeriesPreprocessor(lookback_window=10, test_size=0.2)
    *_, y_test, _, _ = preprocessor.prepare_data(feature_enriched_data)

    unscaled = preprocessor.inverse_transform_target(y_test)
    assert len(unscaled) == len(y_test)
    # Check that price is back in original dollar range (around ~50)
    assert (unscaled > 10.0).all()
    assert (unscaled < 150.0).all()
