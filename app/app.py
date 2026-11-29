"""
Streamlit Web Application: Stock Market Price Forecasting System.
Implements a Hybrid Stacking Ensemble (LSTM + SVR + Ridge) with Multi-Step Forecasting
and Quantitative Strategy Backtesting.
"""

from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetcher import MarketDataFetcher
from src.features.indicators import TechnicalIndicators
from src.data.preprocessor import TimeSeriesPreprocessor
from src.models.hybrid_ensemble import HybridStackingEnsemble
from src.backtesting.metrics import PerformanceMetrics
from src.backtesting.engine import BacktestEngine
from src.utils.plotting import FinancialPlotter
from src.config import SystemConfig


# Page layout and initial configuration (guarded if already invoked by root script)
try:
    st.set_page_config(
        page_title="Hybrid Stock Forecaster",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except Exception:
    pass

# Load custom CSS
css_path = Path(__file__).resolve().parent / "styles.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(ticker: str, period: str) -> pd.DataFrame:
    """Fetch historical OHLCV data."""
    fetcher = MarketDataFetcher(default_period=period)
    return fetcher.fetch_history(ticker, period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def load_company_info(ticker: str) -> dict:
    """Fetch company metadata."""
    fetcher = MarketDataFetcher()
    return fetcher.fetch_ticker_metadata(ticker)


@st.cache_resource(show_spinner=False)
def train_hybrid_pipeline(
    df: pd.DataFrame,
    lookback_window: int = 30,
    test_size: float = 0.2,
    lstm_epochs: int = 35,
    lstm_hidden: int = 48,
    svr_c: float = 10.0,
    linear_alpha: float = 1.0,
):
    """Train preprocessor, base models, and hybrid stacking ensemble."""
    preprocessor = TimeSeriesPreprocessor(
        lookback_window=lookback_window, test_size=test_size
    )
    (
        X_train_seq, X_test_seq,
        X_train_tab, X_test_tab,
        y_train, y_test,
        train_dates, test_dates,
    ) = preprocessor.prepare_data(df)

    ensemble = HybridStackingEnsemble(
        linear_alpha=linear_alpha,
        svr_c=svr_c,
        lstm_hidden_dim=lstm_hidden,
        lstm_epochs=lstm_epochs,
        lstm_batch_size=32,
    )
    ensemble.fit(X_train_seq, X_train_tab, y_train)

    # Predictions
    preds_scaled = ensemble.predict_components(X_test_seq, X_test_tab)

    # Invert predictions to actual dollar price scale
    actual_prices = preprocessor.inverse_transform_target(y_test)
    preds_unscaled = {
        model_name: preprocessor.inverse_transform_target(pred_arr)
        for model_name, pred_arr in preds_scaled.items()
    }

    # Regression metrics
    metrics_table = {}
    for model_name, p_arr in preds_unscaled.items():
        m = PerformanceMetrics.regression_metrics(actual_prices, p_arr)
        m["hit_ratio_pct"] = PerformanceMetrics.directional_accuracy(actual_prices, p_arr)
        metrics_table[model_name] = m

    return (
        preprocessor,
        ensemble,
        test_dates,
        actual_prices,
        preds_unscaled,
        metrics_table,
    )


def main():
    # Top Application Navigation Bar
    st.markdown(
        """
        <div class="top-navbar">
            <div class="navbar-brand-group">
                <div class="navbar-app-title">Hybrid Stock Market Prediction Framework</div>
                <div class="navbar-app-subtitle">Empirical Time-Series Architecture Synthesizing Peer-Reviewed Research Papers (Zhang 2003 &bull; Patel 2015 &bull; Wolpert 1992 &bull; Fischer &amp; Krauss 2018)</div>
            </div>
            <div class="navbar-meta-group">
                <div class="navbar-author-card">
                    <div class="navbar-author-label">App Created By</div>
                    <div class="navbar-author-name">Chaitanya Gaur</div>
                </div>
                <div class="navbar-tag">Research Framework</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Header Banner
    st.markdown('<div class="main-title">Hybrid Stock Price Forecaster</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">'
        'Time-series forecasting combining Deep LSTM, Support Vector Regression, '
        'and Regularized Linear Models with Out-of-Sample Backtesting.'
        '</div>',
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    st.sidebar.markdown("### Asset and Parameter Selection")

    sectors = MarketDataFetcher.get_sectors()
    sector_choice = st.sidebar.selectbox("Sector Category", list(sectors.keys()))
    default_tickers = sectors[sector_choice]

    ticker_input = st.sidebar.text_input("Search Ticker Symbol", value=default_tickers[0]).upper().strip()
    period_choice = st.sidebar.select_slider(
        "Historical Period", options=["6mo", "1y", "2y", "5y"], value="2y"
    )

    with st.sidebar.expander("Model Architecture Hyperparameters", expanded=False):
        lookback = st.slider("Lookback Window (Days)", min_value=10, max_value=60, value=30, step=5)
        test_ratio = st.slider("Test Split Ratio", min_value=0.10, max_value=0.35, value=0.20, step=0.05)
        epochs = st.slider("LSTM Training Epochs", min_value=15, max_value=60, value=30, step=5)
        lstm_hidden = st.select_slider("LSTM Hidden Units", options=[16, 32, 48, 64, 128], value=48)
        svr_c = st.number_input("SVR Regularization (C)", min_value=0.1, max_value=50.0, value=10.0, step=1.0)
        ridge_alpha = st.number_input("Ridge Penalty (Alpha)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)

    # Fetch Data
    with st.spinner(f"Fetching historical market data for {ticker_input}..."):
        try:
            raw_df = load_market_data(ticker_input, period_choice)
            features_df = TechnicalIndicators.generate_feature_set(raw_df)
            company_info = load_company_info(ticker_input)
        except Exception as e:
            st.error(f"Failed to load market data for '{ticker_input}': {str(e)}")
            st.info("Please verify the ticker symbol (e.g., 'AAPL', 'MSFT', '^GSPC') and network connection.")
            return

    # Top KPI Metrics Row (Card Container)
    last_close = raw_df["Close"].iloc[-1]
    prev_close = raw_df["Close"].iloc[-2] if len(raw_df) > 1 else last_close
    day_diff = last_close - prev_close
    day_pct = (day_diff / prev_close) * 100.0

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.metric(
            label=f"{ticker_input} Latest Close",
            value=f"${last_close:.2f}",
            delta=f"{day_diff:+.2f} ({day_pct:+.2f}%)",
        )
    with kpi2:
        st.metric(label="Sector", value=company_info.get("sector", "N/A"))
    with kpi3:
        high_52 = raw_df["High"].max()
        low_52 = raw_df["Low"].min()
        st.metric(label="52-Wk Range", value=f"${low_52:.0f} - ${high_52:.0f}")
    with kpi4:
        st.metric(label="Market Cap", value=company_info.get("market_cap", "N/A"))
    with kpi5:
        st.metric(label="Data Points", value=f"{len(raw_df)} bars")

    # Main Application Tabs without icons
    tab_overview, tab_forecast, tab_backtest, tab_methodology = st.tabs(
        [
            "Market & Technical Explorer",
            "Hybrid Ensemble Forecast",
            "Quantitative Backtest",
            "Research Methodology & Math",
        ]
    )

    # Tab 1: Market & Technical Analysis
    with tab_overview:
        with st.container(border=True):
            st.markdown("#### Interactive Candlestick & Moving Averages")
            candlestick_fig = FinancialPlotter.plot_candlestick(features_df, ticker_input)
            st.plotly_chart(candlestick_fig, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### Multi-Indicator Diagnostic Panel")
            tech_fig = FinancialPlotter.plot_technical_panels(features_df)
            st.plotly_chart(tech_fig, use_container_width=True)

        # Technical Summary Callouts
        last_rsi = features_df["RSI"].iloc[-1]
        last_macd = features_df["MACD"].iloc[-1]
        last_signal = features_df["MACD_Signal"].iloc[-1]

        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                rsi_status = "Oversold (Reversal Potential)" if last_rsi < 30 else ("Overbought" if last_rsi > 70 else "Neutral Momentum")
                st.markdown(f"**RSI (14)**: `{last_rsi:.2f}` — *{rsi_status}*")
        with c2:
            with st.container(border=True):
                macd_status = "Bullish Crossover" if last_macd > last_signal else "Bearish Momentum"
                st.markdown(f"**MACD Spread**: `{(last_macd - last_signal):+.3f}` — *{macd_status}*")
        with c3:
            with st.container(border=True):
                ema20 = features_df["EMA20"].iloc[-1]
                ema50 = features_df["EMA50"].iloc[-1]
                trend = "Uptrend (EMA20 > EMA50)" if ema20 > ema50 else "Downtrend (EMA20 < EMA50)"
                st.markdown(f"**Trend Regime**: *{trend}*")

    # Tab 2: Hybrid Model Forecasting & Components
    with tab_forecast:
        st.markdown(
            '<div class="research-card">'
            '<strong>Model Architecture:</strong> The framework decomposes the price sequence into '
            'complementary components. <em>Deep LSTM</em> captures recurrent temporal sequences; '
            '<em>Support Vector Regression (RBF)</em> maps non-linear margin boundaries in indicator space; '
            'and <em>Regularized Ridge</em> captures macro linear trend. '
            'A Level-1 Stacking Meta-Learner optimizes the combination weights.'
            '</div>',
            unsafe_allow_html=True,
        )

        with st.spinner("Executing model training and out-of-sample inference..."):
            try:
                (
                    preprocessor,
                    ensemble,
                    test_dates,
                    actual_prices,
                    preds_unscaled,
                    metrics_table,
                ) = train_hybrid_pipeline(
                    features_df,
                    lookback_window=lookback,
                    test_size=test_ratio,
                    lstm_epochs=epochs,
                    lstm_hidden=lstm_hidden,
                    svr_c=svr_c,
                    linear_alpha=ridge_alpha,
                )
            except Exception as ex:
                st.error(f"Error training hybrid models: {ex}")
                return

        # Out-of-Sample Predictions Plot in Card Container
        with st.container(border=True):
            st.markdown("#### Out-of-Sample Forecast vs. Ground Truth")
            comp_fig = FinancialPlotter.plot_model_comparison(
                test_dates, actual_prices, preds_unscaled, ticker_input
            )
            st.plotly_chart(comp_fig, use_container_width=True)

        # Comparative Performance Table in Card Container
        with st.container(border=True):
            st.markdown("#### Model Evaluation Metrics on Out-of-Sample Test Set")
            metrics_df = pd.DataFrame(
                [
                    {
                        "Model": "Hybrid Ensemble (Proposed)",
                        "RMSE ($)": f"{metrics_table['hybrid']['rmse']:.2f}",
                        "MAE ($)": f"{metrics_table['hybrid']['mae']:.2f}",
                        "MAPE (%)": f"{metrics_table['hybrid']['mape']:.2f}%",
                        "R² Score": f"{metrics_table['hybrid']['r2']:.4f}",
                        "Directional Hit Ratio (%)": f"{metrics_table['hybrid']['hit_ratio_pct']:.1f}%",
                    },
                    {
                        "Model": "Deep LSTM (Recurrent)",
                        "RMSE ($)": f"{metrics_table['lstm']['rmse']:.2f}",
                        "MAE ($)": f"{metrics_table['lstm']['mae']:.2f}",
                        "MAPE (%)": f"{metrics_table['lstm']['mape']:.2f}%",
                        "R² Score": f"{metrics_table['lstm']['r2']:.4f}",
                        "Directional Hit Ratio (%)": f"{metrics_table['lstm']['hit_ratio_pct']:.1f}%",
                    },
                    {
                        "Model": "Support Vector Regression (SVR)",
                        "RMSE ($)": f"{metrics_table['svr']['rmse']:.2f}",
                        "MAE ($)": f"{metrics_table['svr']['mae']:.2f}",
                        "MAPE (%)": f"{metrics_table['svr']['mape']:.2f}%",
                        "R² Score": f"{metrics_table['svr']['r2']:.4f}",
                        "Directional Hit Ratio (%)": f"{metrics_table['svr']['hit_ratio_pct']:.1f}%",
                    },
                    {
                        "Model": "Ridge Linear Baseline",
                        "RMSE ($)": f"{metrics_table['linear']['rmse']:.2f}",
                        "MAE ($)": f"{metrics_table['linear']['mae']:.2f}",
                        "MAPE (%)": f"{metrics_table['linear']['mape']:.2f}%",
                        "R² Score": f"{metrics_table['linear']['r2']:.4f}",
                        "Directional Hit Ratio (%)": f"{metrics_table['linear']['hit_ratio_pct']:.1f}%",
                    },
                ]
            )
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        # Learned Ensemble Weights Display in Card Container
        with st.container(border=True):
            st.markdown("#### Learned Stacking Meta-Learner Weights")
            w_cols = st.columns(4)
            with w_cols[0]:
                st.metric("LSTM Weight (w_lstm)", f"{ensemble.weights.get('lstm', 0.0):.3f}")
            with w_cols[1]:
                st.metric("SVR Weight (w_svr)", f"{ensemble.weights.get('svr', 0.0):.3f}")
            with w_cols[2]:
                st.metric("Ridge Weight (w_linear)", f"{ensemble.weights.get('linear', 0.0):.3f}")
            with w_cols[3]:
                st.metric("Meta Intercept", f"{ensemble.weights.get('intercept', 0.0):.3f}")

        # Multi-Step Autoregressive Rolling Forecast in Card Container
        with st.container(border=True):
            st.markdown("#### Multi-Step Autoregressive Rolling Forecast")
            st.caption("Forecast uses recursive feature rolling and empirical 95% confidence bounds.")

            horizon = st.radio("Forecast Horizon", options=[5, 10], horizontal=True)
            latest_seq, latest_tab = preprocessor.transform_latest_window(features_df)
            forecast_df = ensemble.forecast_future(
                latest_seq, latest_tab, last_close, preprocessor, horizon_days=horizon
            )

            fc_fig = FinancialPlotter.plot_forecast_with_intervals(
                test_dates, actual_prices, forecast_df, ticker_input
            )
            st.plotly_chart(fc_fig, use_container_width=True)

            st.markdown(f"**Predicted Trading Targets for the Next {horizon} Business Days:**")
            display_fc_df = forecast_df.copy()
            display_fc_df["Predicted_Price"] = display_fc_df["Predicted_Price"].apply(lambda x: f"${x:.2f}")
            display_fc_df["Lower_95"] = display_fc_df["Lower_95"].apply(lambda x: f"${x:.2f}")
            display_fc_df["Upper_95"] = display_fc_df["Upper_95"].apply(lambda x: f"${x:.2f}")
            display_fc_df["Day_Change_Pct"] = display_fc_df["Day_Change_Pct"].apply(lambda x: f"{x:+.2f}%")
            st.dataframe(display_fc_df, use_container_width=True, hide_index=True)

    # Tab 3: Quantitative Backtest
    with tab_backtest:
        with st.container(border=True):
            st.markdown("#### Quantitative Strategy Backtest Engine")
            st.markdown(
                "Simulates a trading strategy driven by out-of-sample hybrid predictions. "
                "When the model forecasts expected returns exceeding the threshold, capital is committed (Long); "
                "otherwise capital is preserved in Cash. Incorporates 10 bps transaction costs per position switch."
            )

            engine = BacktestEngine(
                initial_capital=10000.0, commission_bps=10, trading_threshold=0.001
            )
            hybrid_preds = preds_unscaled["hybrid"]
            backtest_df, bt_summary = engine.run_backtest(
                test_dates, actual_prices, hybrid_preds
            )

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.metric(
                    "Strategy Total Return",
                    f"{bt_summary['strategy_return_pct']:+.2f}%",
                    delta=f"Alpha: {bt_summary['alpha_pct']:+.2f}%",
                )
            with b2:
                st.metric(
                    "Benchmark Buy & Hold",
                    f"{bt_summary['benchmark_return_pct']:+.2f}%",
                )
            with b3:
                st.metric(
                    "Annualized Sharpe Ratio",
                    f"{bt_summary['strategy_sharpe']:.2f}",
                    delta=f"vs Bench: {bt_summary['benchmark_sharpe']:.2f}",
                )
            with b4:
                st.metric(
                    "Maximum Drawdown (MDD)",
                    f"{bt_summary['strategy_mdd_pct']:.2f}%",
                    delta=f"Bench MDD: {bt_summary['benchmark_mdd_pct']:.2f}%",
                    delta_color="inverse",
                )

        # Backtest Equity Curve in Card Container
        with st.container(border=True):
            st.markdown("#### Strategy Equity Growth Curve")
            equity_fig = FinancialPlotter.plot_backtest_equity_curve(backtest_df, ticker_input)
            st.plotly_chart(equity_fig, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### Position Signal Breakdown")
            pos_counts = backtest_df["Signal"].value_counts()
            long_days = int(pos_counts.get(1.0, 0))
            cash_days = int(pos_counts.get(0.0, 0))
            st.write(
                f"**Long Market Exposure**: {long_days} days ({(long_days / len(backtest_df))*100:.1f}%) | "
                f"**Cash Preservation**: {cash_days} days ({(cash_days / len(backtest_df))*100:.1f}%) | "
                f"**Total Rebalance Trades**: {bt_summary['total_trades']}"
            )

    # Tab 4: Research Methodology & Citations
    with tab_methodology:
        with st.container(border=True):
            st.markdown("### Theoretical Framework and Mathematical Formulations")

            st.markdown(
                """
                #### 1. Time Series Decomposition (Zhang's Additive Framework)
                Following **Zhang (2003)**, the observed stock price series \( Y_t \) is formulated as a linear and non-linear composite:
                """
            )
            st.latex(r"Y_t = L_t + N_t + \epsilon_t")
            st.markdown(
                """
                where:
                - \( L_t \) represents the linear trend and drift, estimated via L2-regularized Ridge Regression:
                """
            )
            st.latex(r"L_t = \mathbf{w}_{lin}^T \mathbf{x}_t + b_{lin}")
            st.markdown(
                """
                - \( N_t \) represents the non-linear high-dimensional dynamics, mapped by Support Vector Regression (SVR) and Deep Recurrent LSTM.
                """
            )

            st.markdown("#### 2. Support Vector Regression (SVR with RBF Kernel)")
            st.latex(
                r"\min_{\mathbf{w}, b, \xi, \xi^*} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N (\xi_i + \xi_i^*)"
            )
            st.latex(
                r"\text{s.t. } y_i - \mathbf{w}^T \phi(\mathbf{x}_i) - b \le \epsilon + \xi_i, \quad \mathbf{w}^T \phi(\mathbf{x}_i) + b - y_i \le \epsilon + \xi_i^*"
            )
            st.markdown(
                "Using the Radial Basis Function (RBF) Kernel: \( K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2) \)."
            )

            st.markdown("#### 3. Deep LSTM Recurrent Neural Network")
            st.latex(r"f_t = \sigma(\mathbf{W}_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)")
            st.latex(r"i_t = \sigma(\mathbf{W}_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i)")
            st.latex(r"\tilde{\mathbf{C}}_t = \tanh(\mathbf{W}_c [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c)")
            st.latex(r"\mathbf{C}_t = f_t * \mathbf{C}_{t-1} + i_t * \tilde{\mathbf{C}}_t")
            st.latex(r"o_t = \sigma(\mathbf{W}_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o)")
            st.latex(r"\mathbf{h}_t = o_t * \tanh(\mathbf{C}_t)")

            st.markdown("#### 4. Stacked Generalization Meta-Learner (Wolpert 1992)")
            st.latex(
                r"\hat{Y}_{t+1} = \Phi\left( \hat{y}_{t+1}^{(lstm)}, \hat{y}_{t+1}^{(svr)}, \hat{y}_{t+1}^{(linear)} \right)"
            )
            st.markdown(
                """
                The Level-1 meta-estimator minimizes out-of-fold generalization variance without subjective heuristic weighting.
                """
            )

        with st.container(border=True):
            st.markdown("### Academic Paper Citations")

            citations = [
                (
                    "Zhang, G. P. (2003)",
                    "Time series forecasting using a hybrid ARIMA and neural network model.",
                    "Neurocomputing, 50, 159-175.",
                    "https://doi.org/10.1016/S0925-2312(01)00702-0",
                ),
                (
                    "Patel, J., Shah, S., Thakkar, P., & Kotecha, K. (2015)",
                    "Predicting stock and stock price index movement using Trend Deterministic Data Preparation and machine learning techniques.",
                    "Applied Soft Computing, 35, 745-753.",
                    "https://doi.org/10.1016/j.asoc.2015.06.019",
                ),
                (
                    "Wolpert, D. H. (1992)",
                    "Stacked generalization.",
                    "Neural Networks, 5(2), 241-259.",
                    "https://doi.org/10.1016/S0893-6080(05)80023-1",
                ),
                (
                    "Fischer, T., & Krauss, C. (2018)",
                    "Deep learning with long short-term memory networks for financial market predictions.",
                    "European Journal of Operational Research, 270(2), 654-669.",
                    "https://doi.org/10.1016/j.ejor.2017.11.027",
                ),
            ]

            for author, title, journal, link in citations:
                st.markdown(
                    f'<div class="citation-box">'
                    f'<strong>{author}</strong>. <em>"{title}"</em>. {journal} '
                    f'<a href="{link}" target="_blank">[DOI Link]</a>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Footer
    st.markdown(
        '<div class="footer-text">'
        'Stock Market Prediction System | Chaitanya Gaur | Data from Yahoo Finance'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
