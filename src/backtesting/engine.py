"""
Walk-forward quantitative trading strategy backtester and benchmark simulator.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from src.backtesting.metrics import PerformanceMetrics
from src.utils.logger import get_logger

logger = get_logger("BacktestEngine")


class BacktestEngine:
    """Simulates trading strategy performance driven by model predictions against Buy-and-Hold."""

    def __init__(
        self,
        initial_capital: float = 10000.0,
        commission_bps: int = 10,
        trading_threshold: float = 0.001,
    ):
        self.initial_capital = initial_capital
        self.commission = commission_bps / 10000.0
        self.threshold = trading_threshold

    def run_backtest(
        self,
        dates: pd.DatetimeIndex,
        actual_prices: np.ndarray,
        predicted_prices: np.ndarray,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Execute backtest simulation.

        Strategy Logic:
        - If Expected Return (Pred_Price / Curr_Price - 1) > threshold: GO LONG (1.0)
        - Else: GO TO CASH (0.0)

        Returns:
            df_results: Time series of strategy equity vs benchmark.
            metrics_summary: Quantitative risk-return comparison summary.
        """
        prices = np.asarray(actual_prices, dtype=float)
        preds = np.asarray(predicted_prices, dtype=float)

        n = len(prices)
        if n < 5:
            raise ValueError("Insufficient data points to execute backtest.")

        # Actual market returns
        market_returns = np.zeros(n)
        market_returns[1:] = (prices[1:] - prices[:-1]) / prices[:-1]

        # Predicted expected returns for next step
        # Shift signal so prediction at t drives position taken for t+1
        signals = np.zeros(n)
        for t in range(n - 1):
            expected_ret = (preds[t + 1] - prices[t]) / (prices[t] + 1e-10)
            if expected_ret > self.threshold:
                signals[t] = 1.0  # Long
            else:
                signals[t] = 0.0  # Cash

        # Position transitions (transaction costs)
        pos_changes = np.abs(np.diff(signals, prepend=0))
        costs = pos_changes * self.commission

        # Strategy returns
        strategy_returns = (signals * market_returns) - costs

        # Cumulative Equity Curves
        strat_equity = self.initial_capital * np.cumprod(1.0 + strategy_returns)
        bench_equity = self.initial_capital * np.cumprod(1.0 + market_returns)

        # Performance calculations
        total_trades = int(np.sum(pos_changes > 0))
        strat_total_return = float(((strat_equity[-1] / self.initial_capital) - 1.0) * 100.0)
        bench_total_return = float(((bench_equity[-1] / self.initial_capital) - 1.0) * 100.0)

        strat_sharpe = PerformanceMetrics.annualized_sharpe_ratio(strategy_returns)
        bench_sharpe = PerformanceMetrics.annualized_sharpe_ratio(market_returns)

        strat_mdd = PerformanceMetrics.maximum_drawdown(strat_equity)
        bench_mdd = PerformanceMetrics.maximum_drawdown(bench_equity)

        hit_ratio = PerformanceMetrics.directional_accuracy(prices, preds)

        df_results = pd.DataFrame(
            {
                "Actual_Price": prices,
                "Predicted_Price": preds,
                "Signal": signals,
                "Strategy_Return": strategy_returns,
                "Market_Return": market_returns,
                "Strategy_Equity": strat_equity,
                "Benchmark_Equity": bench_equity,
            },
            index=dates,
        )

        metrics_summary = {
            "strategy_return_pct": round(strat_total_return, 2),
            "benchmark_return_pct": round(bench_total_return, 2),
            "strategy_sharpe": strat_sharpe,
            "benchmark_sharpe": bench_sharpe,
            "strategy_mdd_pct": strat_mdd,
            "benchmark_mdd_pct": bench_mdd,
            "directional_hit_ratio_pct": hit_ratio,
            "total_trades": total_trades,
            "alpha_pct": round(strat_total_return - bench_total_return, 2),
        }

        logger.info(
            f"Backtest executed: Strategy Return={strat_total_return:.2f}% | "
            f"Benchmark={bench_total_return:.2f}% | Sharpe={strat_sharpe:.2f} | Hit Ratio={hit_ratio:.1f}%"
        )

        return df_results, metrics_summary
