"""
Interactive financial chart visualization utilities using Plotly.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class FinancialPlotter:
    """Builds interactive, high-resolution financial and model diagnostic charts."""

    TEMPLATE = "plotly_white"

    @classmethod
    def plot_candlestick(cls, df: pd.DataFrame, ticker: str) -> go.Figure:
        """Interactive Candlestick chart with Volume and Moving Average overlays."""
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.75, 0.25],
        )

        # Candlestick
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
            ),
            row=1,
            col=1,
        )

        # Moving Averages
        if "EMA20" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA20"], name="EMA 20", line=dict(color="#FFA726", width=1.5)),
                row=1,
                col=1,
            )
        if "EMA50" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA50"], name="EMA 50", line=dict(color="#29B6F6", width=1.5)),
                row=1,
                col=1,
            )
        if "EMA200" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA200"], name="EMA 200", line=dict(color="#AB47BC", width=1.5)),
                row=1,
                col=1,
            )

        # Volume Bar
        vol_colors = [
            "#26A69A" if c >= o else "#EF5350"
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                name="Volume",
                marker_color=vol_colors,
                opacity=0.7,
            ),
            row=2,
            col=1,
        )

        fig.update_layout(
            title=dict(
                text=f"{ticker} Price Action & Moving Averages",
                x=0.01,
                y=0.98,
                xanchor="left",
                font=dict(size=14, color="#94A3B8"),
            ),
            template=cls.TEMPLATE,
            height=580,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            margin=dict(l=45, r=40, t=40, b=65),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.12,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (Shares)", row=2, col=1)
        return fig

    @classmethod
    def plot_technical_panels(cls, df: pd.DataFrame) -> go.Figure:
        """3-row subplot panel for Bollinger Bands, RSI, and MACD."""
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.45, 0.25, 0.30],
            subplot_titles=("Bollinger Bands Envelope", "Relative Strength Index (RSI 14)", "MACD (12, 26, 9)"),
        )

        # 1. Bollinger Bands
        if "BB_Upper" in df.columns and "BB_Lower" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["BB_Upper"], name="Upper Band", line=dict(color="rgba(100,100,100,0.4)")),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["BB_Lower"],
                    name="Lower Band",
                    line=dict(color="rgba(100,100,100,0.4)"),
                    fill="tonexty",
                    fillcolor="rgba(100,100,250,0.08)",
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["BB_Mid"], name="SMA 20 (Basis)", line=dict(color="gray", dash="dot")),
                row=1, col=1
            )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["Close"], name="Close Price", line=dict(color="#1E88E5", width=2)),
            row=1, col=1
        )

        # 2. RSI
        if "RSI" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#8E24AA", width=1.8)),
                row=2, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="#E53935", opacity=0.6, row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="#43A047", opacity=0.6, row=2, col=1)

        # 3. MACD
        if "MACD" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#1E88E5", width=1.6)),
                row=3, col=1
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#FB8C00", width=1.6)),
                row=3, col=1
            )
            hist_colors = ["#26A69A" if v >= 0 else "#EF5350" for v in df["MACD_Hist"]]
            fig.add_trace(
                go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color=hist_colors, opacity=0.7),
                row=3, col=1
            )

        fig.update_layout(
            template=cls.TEMPLATE,
            height=700,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            margin=dict(l=45, r=40, t=45, b=60),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.08,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
        return fig

    @classmethod
    def plot_model_comparison(
        cls,
        dates: pd.DatetimeIndex,
        actual: np.ndarray,
        preds: Dict[str, np.ndarray],
        ticker: str,
    ) -> go.Figure:
        """Plot Actual vs Hybrid vs Base Model Predictions."""
        fig = go.Figure()

        # Actual Price
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=actual,
                name="Actual Price",
                line=dict(color="#F8FAFC", width=2.5),
            )
        )

        # Hybrid Ensemble
        if "hybrid" in preds:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=preds["hybrid"],
                    name="Hybrid Ensemble",
                    line=dict(color="#0284C7", width=2.5),
                )
            )

        # Base Models
        if "lstm" in preds:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=preds["lstm"],
                    name="Deep LSTM",
                    line=dict(color="#059669", width=1.5, dash="dash"),
                )
            )
        if "svr" in preds:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=preds["svr"],
                    name="SVR (RBF)",
                    line=dict(color="#7C3AED", width=1.5, dash="dot"),
                )
            )
        if "linear" in preds:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=preds["linear"],
                    name="Ridge Linear",
                    line=dict(color="#D97706", width=1.5, dash="dashdot"),
                )
            )

        fig.update_layout(
            title=dict(
                text=f"{ticker} Out-of-Sample Predictions vs. Ground Truth",
                x=0.01,
                y=0.98,
                xanchor="left",
                font=dict(size=14, color="#94A3B8"),
            ),
            template=cls.TEMPLATE,
            height=520,
            hovermode="x unified",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1"),
            ),
            margin=dict(l=45, r=40, t=40, b=75),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    @classmethod
    def plot_forecast_with_intervals(
        cls,
        hist_dates: pd.DatetimeIndex,
        hist_prices: np.ndarray,
        forecast_df: pd.DataFrame,
        ticker: str,
    ) -> go.Figure:
        """Plot recent historical prices stitched with future forecast and 95% confidence bands."""
        fig = go.Figure()

        # Recent history (last 40 points)
        recent_n = min(40, len(hist_dates))
        recent_dates = hist_dates[-recent_n:]
        recent_prices = hist_prices[-recent_n:]

        fig.add_trace(
            go.Scatter(
                x=recent_dates,
                y=recent_prices,
                name="Recent Close",
                line=dict(color="#CBD5E1", width=2),
            )
        )

        # Connect last actual point to first forecast point
        stitch_dates = [recent_dates[-1]] + list(pd.to_datetime(forecast_df["Date"]))
        stitch_prices = [recent_prices[-1]] + list(forecast_df["Predicted_Price"])
        stitch_upper = [recent_prices[-1]] + list(forecast_df["Upper_95"])
        stitch_lower = [recent_prices[-1]] + list(forecast_df["Lower_95"])

        # 95% Confidence Band
        fig.add_trace(
            go.Scatter(
                x=stitch_dates,
                y=stitch_upper,
                name="95% Upper Bound",
                line=dict(color="rgba(16, 185, 129, 0.2)"),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=stitch_dates,
                y=stitch_lower,
                name="95% Confidence Interval",
                line=dict(color="rgba(16, 185, 129, 0.2)"),
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.15)",
            )
        )

        # Future Forecast Line
        fig.add_trace(
            go.Scatter(
                x=stitch_dates,
                y=stitch_prices,
                name="Hybrid Forecast",
                mode="lines+markers",
                line=dict(color="#10B981", width=2.5, dash="dash"),
                marker=dict(size=6, color="#047857"),
            )
        )

        fig.update_layout(
            title=dict(
                text=f"{ticker} Multi-Step Autoregressive Rolling Forecast (Next {len(forecast_df)} Days)",
                x=0.01,
                y=0.98,
                xanchor="left",
                font=dict(size=14, color="#94A3B8"),
            ),
            template=cls.TEMPLATE,
            height=480,
            hovermode="x unified",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1"),
            ),
            margin=dict(l=45, r=40, t=40, b=70),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    @classmethod
    def plot_backtest_equity_curve(
        cls, backtest_df: pd.DataFrame, ticker: str
    ) -> go.Figure:
        """Plot Strategy Equity Curve vs Buy-and-Hold Benchmark."""
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=backtest_df.index,
                y=backtest_df["Strategy_Equity"],
                name="Hybrid ML Strategy",
                line=dict(color="#0284C7", width=2.5),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=backtest_df.index,
                y=backtest_df["Benchmark_Equity"],
                name="Buy & Hold Benchmark",
                line=dict(color="#9CA3AF", width=2, dash="dash"),
            )
        )

        fig.update_layout(
            title=dict(
                text=f"Walk-Forward Backtest Equity Growth: {ticker} ($10k Capital)",
                x=0.01,
                y=0.98,
                xanchor="left",
                font=dict(size=14, color="#94A3B8"),
            ),
            template=cls.TEMPLATE,
            height=480,
            hovermode="x unified",
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1"),
            ),
            margin=dict(l=45, r=40, t=40, b=70),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig
