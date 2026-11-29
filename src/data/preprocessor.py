"""
Time-series preprocessing, train-test splitting without lookahead leakage,
and rolling sequence window generator for deep learning and tabular models.
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


class TimeSeriesMinMaxScaler:
    """Vectorized min-max normalizer implemented in pure NumPy for deterministic cross-platform execution."""

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0)):
        self.min_val = float(feature_range[0])
        self.max_val = float(feature_range[1])
        self.data_min_ = None
        self.data_max_ = None

    def fit(self, X: np.ndarray) -> "TimeSeriesMinMaxScaler":
        arr = np.asarray(X, dtype=float)
        self.data_min_ = np.nanmin(arr, axis=0)
        self.data_max_ = np.nanmax(arr, axis=0)
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        rng = self.data_max_ - self.data_min_
        rng = np.where(rng == 0.0, 1.0, rng)
        norm = (arr - self.data_min_) / rng
        return norm * (self.max_val - self.min_val) + self.min_val

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        rng = self.data_max_ - self.data_min_
        rng = np.where(rng == 0.0, 1.0, rng)
        norm = (arr - self.min_val) / (self.max_val - self.min_val)
        return norm * rng + self.data_min_


from src.utils.logger import get_logger

logger = get_logger("Preprocessor")


class TimeSeriesPreprocessor:
    """Preprocesses financial time-series features with leak-free chronological scaling."""

    FEATURE_COLUMNS = [
        "Open", "High", "Low", "Close", "Volume",
        "EMA20", "EMA50", "EMA200",
        "RSI", "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Mid", "BB_Upper", "BB_Lower", "BB_PctB", "BB_Width",
        "ATR", "Log_Return", "Return_5d", "Rolling_Vol_20", "Momentum_5", "Vol_Ratio"
    ]

    def __init__(self, lookback_window: int = 30, test_size: float = 0.2):
        self.lookback_window = lookback_window
        self.test_size = test_size
        self.feature_scaler = TimeSeriesMinMaxScaler(feature_range=(0.0, 1.0))
        self.target_scaler = TimeSeriesMinMaxScaler(feature_range=(0.0, 1.0))
        self.fitted = False
        self.feature_names: List[str] = []

    def prepare_data(
        self, df: pd.DataFrame, target_col: str = "Target_Close"
    ) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex
    ]:
        """
        Split and transform data into aligned tabular and 3D sequence arrays.
        """
        available_features = [col for col in self.FEATURE_COLUMNS if col in df.columns]
        if not available_features:
            raise ValueError("Dataframe does not contain required feature columns.")

        self.feature_names = available_features

        features_df = df[available_features].copy()
        target_series = df[target_col].copy()
        dates = df.index

        # Chronological train-test split index
        split_idx = int(len(df) * (1.0 - self.test_size))
        if split_idx <= self.lookback_window + 10:
            raise ValueError(
                f"Insufficient historical data ({len(df)} records) for lookback window {self.lookback_window}."
            )

        train_feats_raw = features_df.iloc[:split_idx]
        test_feats_raw = features_df.iloc[split_idx:]

        train_target_raw = target_series.iloc[:split_idx].values.reshape(-1, 1)
        test_target_raw = target_series.iloc[split_idx:].values.reshape(-1, 1)

        # Fit scalers STRICTLY on training set only to prevent data leakage
        scaled_train_feats = self.feature_scaler.fit_transform(train_feats_raw)
        scaled_test_feats = self.feature_scaler.transform(test_feats_raw)

        scaled_train_target = self.target_scaler.fit_transform(train_target_raw).flatten()
        scaled_test_target = self.target_scaler.transform(test_target_raw).flatten()
        self.fitted = True

        # Generate sequences for train
        X_train_seq, y_train, train_idx = self._create_sequences(
            scaled_train_feats, scaled_train_target, self.lookback_window
        )
        X_train_tab = scaled_train_feats[self.lookback_window:]

        # For test set, prepend the last `lookback_window` rows from train
        combined_test_feats = np.vstack([
            scaled_train_feats[-self.lookback_window:],
            scaled_test_feats
        ])
        combined_test_target = np.concatenate([
            scaled_train_target[-self.lookback_window:],
            scaled_test_target
        ])

        X_test_seq, y_test, test_idx = self._create_sequences(
            combined_test_feats, combined_test_target, self.lookback_window
        )
        X_test_tab = scaled_test_feats

        train_dates = dates[:split_idx][self.lookback_window:]
        test_dates = dates[split_idx:]

        logger.info(
            f"Preprocessed: Train samples={len(y_train)}, Test samples={len(y_test)}, "
            f"Sequence shape={X_train_seq.shape}, Tabular shape={X_train_tab.shape}"
        )

        return (
            X_train_seq, X_test_seq,
            X_train_tab, X_test_tab,
            y_train, y_test,
            train_dates, test_dates
        )

    def _create_sequences(
        self, features: np.ndarray, targets: np.ndarray, lookback: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct sliding temporal window sequences."""
        num_samples = len(features) - lookback
        X_seq = np.zeros((num_samples, lookback, features.shape[1]), dtype=np.float32)
        y = np.zeros(num_samples, dtype=np.float32)
        indices = np.arange(lookback, len(features))

        for i in range(num_samples):
            X_seq[i] = features[i : i + lookback]
            y[i] = targets[i + lookback]

        return X_seq, y, indices

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Convert scaled target predictions back to original stock price scale."""
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted yet.")
        reshaped = np.asarray(y_scaled).reshape(-1, 1)
        return self.target_scaler.inverse_transform(reshaped).flatten()

    def transform_latest_window(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform the most recent `lookback_window` records for multi-step future forecasting.
        """
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        available_features = [col for col in self.FEATURE_COLUMNS if col in df.columns]
        recent = df[available_features].iloc[-self.lookback_window:]
        scaled = self.feature_scaler.transform(recent)

        seq_window = scaled.reshape(1, self.lookback_window, -1)
        tab_latest = scaled[-1].reshape(1, -1)
        return seq_window, tab_latest
