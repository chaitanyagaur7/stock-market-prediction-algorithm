"""
Unit tests for regression and financial performance metrics.
"""

import numpy as np
import pytest
from src.backtesting.metrics import PerformanceMetrics
from src.backtesting.engine import BacktestEngine
import pandas as pd


def test_regression_metrics():
    y_true = np.array([100.0, 102.0, 105.0, 103.0])
    y_pred = np.array([101.0, 101.5, 104.5, 104.0])

    metrics = PerformanceMetrics.regression_metrics(y_true, y_pred)
    assert metrics["rmse"] > 0.0
    assert metrics["mae"] > 0.0
    assert metrics["mape"] > 0.0
    assert "r2" in metrics


def test_directional_accuracy():
    actual = np.array([100, 105, 102, 108])  # changes: +5 (up), -3 (down), +6 (up)
    pred = np.array([100, 104, 101, 109])    # predictions: up, down, up -> 100% match

    hit_ratio = PerformanceMetrics.directional_accuracy(actual, pred)
    assert hit_ratio == 100.0


def test_sharpe_and_drawdown():
    returns = np.array([0.01, 0.005, -0.002, 0.008, 0.012, -0.003])
    sharpe = PerformanceMetrics.annualized_sharpe_ratio(returns)
    assert isinstance(sharpe, float)

    equity = np.array([10000, 10500, 10200, 10800, 10400])
    mdd = PerformanceMetrics.maximum_drawdown(equity)
    assert mdd > 0.0
    assert mdd <= 100.0


def test_backtest_engine_execution():
    dates = pd.date_range("2026-01-01", periods=10, freq="B")
    actual = np.array([100, 102, 101, 104, 103, 106, 108, 107, 110, 112])
    pred = np.array([101, 103, 102, 105, 104, 107, 109, 108, 111, 113])

    engine = BacktestEngine(initial_capital=10000.0, commission_bps=10, trading_threshold=0.001)
    df_results, summary = engine.run_backtest(dates, actual, pred)

    assert len(df_results) == len(dates)
    assert "Strategy_Equity" in df_results.columns
    assert "strategy_return_pct" in summary
    assert "strategy_sharpe" in summary
    assert summary["total_trades"] >= 0
