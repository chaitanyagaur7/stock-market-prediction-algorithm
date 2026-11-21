"""
Statistical and Financial Quantitative Evaluation Metrics.
"""

from typing import Dict
import numpy as np


class PerformanceMetrics:
    """Computes forecasting accuracy and portfolio risk-adjusted return metrics."""

    @staticmethod
    def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate statistical regression evaluation metrics.

        Returns:
            Dict: 'rmse', 'mae', 'mape', 'r2'.
        """
        y_true = np.asarray(y_true, dtype=float).flatten()
        y_pred = np.asarray(y_pred, dtype=float).flatten()

        mse = float(np.mean((y_true - y_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-10)))) * 100.0

        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        r2 = float(1.0 - (ss_res / (ss_tot + 1e-10)))

        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
        }

    @staticmethod
    def directional_accuracy(
        actual_prices: np.ndarray, predicted_prices: np.ndarray
    ) -> float:
        """
        Directional Accuracy / Hit Ratio: Percentage of time the model
        correctly predicted the market's directional move (up vs down).

        Returns:
            float: Hit ratio percentage in [0, 100].
        """
        actual = np.asarray(actual_prices, dtype=float).flatten()
        pred = np.asarray(predicted_prices, dtype=float).flatten()

        if len(actual) < 2:
            return 0.0

        actual_dir = np.diff(actual) > 0
        pred_dir = (pred[1:] - actual[:-1]) > 0

        matches = np.sum(actual_dir == pred_dir)
        hit_ratio = float((matches / len(actual_dir)) * 100.0)
        return round(hit_ratio, 2)

    @staticmethod
    def annualized_sharpe_ratio(
        daily_returns: np.ndarray, risk_free_rate: float = 0.02
    ) -> float:
        """
        Annualized Sharpe Ratio assuming 252 trading days.
        """
        rets = np.asarray(daily_returns, dtype=float)
        if len(rets) < 5 or np.std(rets) == 0:
            return 0.0

        daily_rf = risk_free_rate / 252.0
        excess_rets = rets - daily_rf
        sharpe = np.sqrt(252.0) * (np.mean(excess_rets) / (np.std(excess_rets) + 1e-10))
        return round(float(sharpe), 3)

    @staticmethod
    def maximum_drawdown(equity_curve: np.ndarray) -> float:
        """
        Maximum Peak-to-Trough Drawdown percentage.
        """
        curve = np.asarray(equity_curve, dtype=float)
        if len(curve) < 2:
            return 0.0

        running_max = np.maximum.accumulate(curve)
        drawdowns = (running_max - curve) / (running_max + 1e-10)
        mdd = float(np.max(drawdowns) * 100.0)
        return round(mdd, 2)
