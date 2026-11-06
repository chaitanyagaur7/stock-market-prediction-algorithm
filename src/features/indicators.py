"""
Technical indicator computation module using vectorized pandas and numpy operations.
Reference: Patel et al. (2015), 'Predicting stock and stock price index movement...'
"""

import numpy as np
import pandas as pd


class TechnicalIndicators:
    """Computes standard and research-grade quantitative technical features."""

    @staticmethod
    def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI) using Wilder's exponential smoothing.

        Args:
            series: Price series (typically Close price).
            period: Lookback window (default 14).

        Returns:
            pd.Series: RSI values bounded in [0, 100].
        """
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        # Exponential moving average with alpha = 1 / period (Wilder's method)
        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.rename("RSI")

    @staticmethod
    def calculate_macd(
        series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> pd.DataFrame:
        """
        Moving Average Convergence Divergence (MACD).

        Args:
            series: Price series.
            fast: Fast EMA span.
            slow: Slow EMA span.
            signal: Signal line EMA span.

        Returns:
            pd.DataFrame: Columns ['MACD', 'MACD_Signal', 'MACD_Hist'].
        """
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        hist = macd - signal_line

        return pd.DataFrame(
            {"MACD": macd, "MACD_Signal": signal_line, "MACD_Hist": hist},
            index=series.index,
        )

    @staticmethod
    def calculate_bollinger_bands(
        series: pd.Series, period: int = 20, num_std: float = 2.0
    ) -> pd.DataFrame:
        """
        Bollinger Bands (%B and BandWidth).

        Args:
            series: Price series.
            period: Moving average window.
            num_std: Standard deviation multiplier.

        Returns:
            pd.DataFrame: Columns ['BB_Mid', 'BB_Upper', 'BB_Lower', 'BB_PctB', 'BB_Width'].
        """
        sma = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = sma + (num_std * std)
        lower = sma - (num_std * std)
        bandwidth = (upper - lower) / (sma + 1e-10)
        pct_b = (series - lower) / (upper - lower + 1e-10)

        return pd.DataFrame(
            {
                "BB_Mid": sma,
                "BB_Upper": upper,
                "BB_Lower": lower,
                "BB_PctB": pct_b,
                "BB_Width": bandwidth,
            },
            index=series.index,
        )

    @staticmethod
    def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range (ATR) volatility estimator.

        Args:
            df: DataFrame containing 'High', 'Low', 'Close'.
            period: Smoothing window.

        Returns:
            pd.Series: ATR values.
        """
        high = df["High"]
        low = df["Low"]
        close_prev = df["Close"].shift(1)

        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        return atr.rename("ATR")

    @classmethod
    def generate_feature_set(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate complete quantitative feature matrix for time-series modeling.

        Args:
            df: OHLCV DataFrame.

        Returns:
            pd.DataFrame: Feature-enriched DataFrame with NaNs removed.
        """
        data = df.copy()

        # Moving Averages
        data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()
        data["EMA50"] = data["Close"].ewm(span=50, adjust=False).mean()
        data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()
        data["SMA20"] = data["Close"].rolling(window=20).mean()
        data["SMA50"] = data["Close"].rolling(window=50).mean()

        # Relative Strength & Momentum
        data["RSI"] = cls.calculate_rsi(data["Close"], period=14)
        macd_df = cls.calculate_macd(data["Close"], 12, 26, 9)
        data = pd.concat([data, macd_df], axis=1)

        # Volatility & Envelopes
        bb_df = cls.calculate_bollinger_bands(data["Close"], 20, 2.0)
        data = pd.concat([data, bb_df], axis=1)
        data["ATR"] = cls.calculate_atr(data, 14)

        # Returns & Volatility
        data["Log_Return"] = np.log(data["Close"] / data["Close"].shift(1))
        data["Return_5d"] = data["Close"].pct_change(5)
        data["Rolling_Vol_20"] = data["Log_Return"].rolling(window=20).std() * np.sqrt(252)
        data["Momentum_5"] = data["Close"] - data["Close"].shift(5)

        # Volume-based indicator: Volume Moving Average ratio
        data["Vol_MA20"] = data["Volume"].rolling(window=20).mean()
        data["Vol_Ratio"] = data["Volume"] / (data["Vol_MA20"] + 1e-10)

        # Next-day Target (Price and Direction)
        data["Target_Close"] = data["Close"].shift(-1)
        data["Target_Return"] = (data["Target_Close"] - data["Close"]) / data["Close"]
        data["Target_Direction"] = (data["Target_Return"] > 0).astype(int)

        # Drop initial lookback rows containing NaNs
        clean_df = data.dropna().copy()
        return clean_df
