"""
Hybrid Stacking Ensemble combining Deep LSTM, Support Vector Regression (SVR),
and Regularized Linear Regression with Meta-Learning and Multi-Step Forecasting.

Academic References:
- Zhang, G. P. (2003). 'Time series forecasting using a hybrid ARIMA and neural network model.'
- Patel, J. et al. (2015). 'Predicting stock and stock price index movement...'
- Wolpert, D. H. (1992). 'Stacked generalization.'
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from src.models.base import BaseForecaster
from src.models.linear_model import RegularizedLinearForecaster
from src.models.svr_model import SVRForecaster
from src.models.lstm_model import LSTMForecaster
from src.utils.logger import get_logger

logger = get_logger("HybridEnsemble")


class HybridStackingEnsemble(BaseForecaster):
    """
    Ensemble forecaster synthesizing:
    1. Deep LSTM (temporal sequence dependencies and autocorrelation)
    2. SVR with RBF kernel (non-linear boundary mapping and margin loss)
    3. Regularized Linear Regression (macro drift and baseline linear trend)
    4. Level-1 Stacking Meta-Estimator (learns optimal combination weights)
    """

    def __init__(
        self,
        linear_alpha: float = 1.0,
        svr_c: float = 10.0,
        svr_epsilon: float = 0.05,
        svr_gamma: str = "scale",
        lstm_hidden_dim: int = 64,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.2,
        lstm_learning_rate: float = 0.005,
        lstm_epochs: int = 45,
        lstm_batch_size: int = 32,
        lstm_patience: int = 8,
        meta_alpha: float = 1.0,
        method: str = "stacking",
    ):
        super().__init__(name="Hybrid_Stacking_Ensemble")
        self.method = method
        self.meta_alpha = meta_alpha

        # Base estimators
        self.linear_model = RegularizedLinearForecaster(alpha=linear_alpha)
        self.svr_model = SVRForecaster(
            kernel="rbf", c_param=svr_c, epsilon=svr_epsilon, gamma=svr_gamma
        )
        self.lstm_model = LSTMForecaster(
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout,
            learning_rate=lstm_learning_rate,
            epochs=lstm_epochs,
            batch_size=lstm_batch_size,
            patience=lstm_patience,
        )

        # Meta-learner: Regularized non-negative constrained Ridge
        self.meta_learner = Ridge(alpha=meta_alpha, positive=True, fit_intercept=True)
        self.weights: Dict[str, float] = {}
        self.residual_std: float = 0.01  # Estimated from training residuals

    def fit(  # type: ignore[override]
        self,
        X_seq: np.ndarray,
        X_tab: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> "HybridStackingEnsemble":
        """
        Fit all base estimators and learn stacking meta-weights.

        Args:
            X_seq: 3D sequence array for LSTM (N, lookback, features).
            X_tab: 2D tabular array for SVR & Linear models (N, features).
            y: Aligned 1D target price array.
        """
        logger.info("Training Level-0 Base Forecasters...")

        # 1. Fit Base Estimators
        self.linear_model.fit(X_tab, y)
        self.svr_model.fit(X_tab, y)
        self.lstm_model.fit(X_seq, y)

        # 2. Generate Base In-Sample / Out-of-Fold Predictions
        pred_linear = self.linear_model.predict(X_tab)
        pred_svr = self.svr_model.predict(X_tab)
        pred_lstm = self.lstm_model.predict(X_seq)

        # 3. Construct Meta-Feature Matrix M in R^(N x 3)
        M_train = np.column_stack([pred_lstm, pred_svr, pred_linear])

        # 4. Fit Meta-Learner or Dynamic Inverse-Variance Weighting
        if self.method == "stacking":
            self.meta_learner.fit(M_train, y)
            coefs = self.meta_learner.coef_
            intercept = self.meta_learner.intercept_
            sum_coefs = np.sum(coefs) + 1e-10
            norm_weights = coefs / sum_coefs

            self.weights = {
                "lstm": float(norm_weights[0]),
                "svr": float(norm_weights[1]),
                "linear": float(norm_weights[2]),
                "intercept": float(intercept),
            }
        else:
            # Dynamic Inverse-Variance Weighting
            var_lstm = np.var(y - pred_lstm) + 1e-8
            var_svr = np.var(y - pred_svr) + 1e-8
            var_lin = np.var(y - pred_linear) + 1e-8

            inv_var = np.array([1.0 / var_lstm, 1.0 / var_svr, 1.0 / var_lin])
            w = inv_var / np.sum(inv_var)

            self.weights = {
                "lstm": float(w[0]),
                "svr": float(w[1]),
                "linear": float(w[2]),
                "intercept": 0.0,
            }

        # Estimate residual standard deviation for confidence bounds
        meta_train_pred = self._combine_predictions(pred_lstm, pred_svr, pred_linear)
        self.residual_std = float(np.std(y - meta_train_pred))

        self.is_fitted = True
        logger.info(
            f"Fitted {self.name} successfully. Learned weights: "
            f"LSTM={self.weights['lstm']:.3f}, SVR={self.weights['svr']:.3f}, Linear={self.weights['linear']:.3f}"
        )
        return self

    def _combine_predictions(
        self, p_lstm: np.ndarray, p_svr: np.ndarray, p_linear: np.ndarray
    ) -> np.ndarray:
        """Combine base predictions using learned meta-parameters."""
        if self.method == "stacking" and hasattr(self.meta_learner, "coef_"):
            M = np.column_stack([p_lstm, p_svr, p_linear])
            return self.meta_learner.predict(M)
        else:
            return (
                self.weights["lstm"] * p_lstm
                + self.weights["svr"] * p_svr
                + self.weights["linear"] * p_linear
                + self.weights.get("intercept", 0.0)
            )

    def predict_components(
        self, X_seq: np.ndarray, X_tab: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Generate predictions for all individual base models and the hybrid ensemble.

        Returns:
            Dict containing arrays for 'lstm', 'svr', 'linear', and 'hybrid'.
        """
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")

        p_lstm = self.lstm_model.predict(X_seq)
        p_svr = self.svr_model.predict(X_tab)
        p_linear = self.linear_model.predict(X_tab)
        p_hybrid = self._combine_predictions(p_lstm, p_svr, p_linear)

        return {
            "lstm": p_lstm,
            "svr": p_svr,
            "linear": p_linear,
            "hybrid": p_hybrid,
        }

    def predict(self, X_seq: np.ndarray, X_tab: Optional[np.ndarray] = None) -> np.ndarray:  # type: ignore[override]
        """Generate hybrid ensemble predictions."""
        if X_tab is None:
            # If only sequence is provided, extract latest timestep for tabular
            X_tab = X_seq[:, -1, :]
        return self.predict_components(X_seq, X_tab)["hybrid"]

    def forecast_future(
        self,
        last_seq_window: np.ndarray,
        last_tab_row: np.ndarray,
        last_actual_price: float,
        preprocessor,
        horizon_days: int = 5,
    ) -> pd.DataFrame:
        """
        Authentic multi-step autoregressive rolling forecast with 95% confidence intervals.
        Replaces random-walk placeholders with real model inference.

        Args:
            last_seq_window: (1, lookback, features) scaled window.
            last_tab_row: (1, features) scaled row.
            last_actual_price: Most recent unscaled closing price.
            preprocessor: TimeSeriesPreprocessor instance for unscaling.
            horizon_days: Number of trading days ahead to forecast.

        Returns:
            pd.DataFrame: Table with Date, Predicted_Price, Lower_95, Upper_95, Expected_Change_Pct.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before running future forecast.")

        curr_seq = last_seq_window.copy()
        curr_tab = last_tab_row.copy()
        curr_price = last_actual_price

        forecast_dates = self._generate_future_business_days(horizon_days)
        forecast_prices: List[float] = []
        lower_bounds: List[float] = []
        upper_bounds: List[float] = []
        pct_changes: List[float] = []

        # Convert residual std to dollar scale
        scaled_unit = np.array([[self.residual_std]])
        dollar_sigma = float(
            preprocessor.target_scaler.inverse_transform(scaled_unit)[0, 0]
            - preprocessor.target_scaler.inverse_transform(np.array([[0.0]]))[0, 0]
        )

        for step in range(1, horizon_days + 1):
            # 1. Generate next scaled prediction
            scaled_pred = self.predict(curr_seq, curr_tab)[0]

            # 2. Invert to actual dollar price
            pred_price = float(preprocessor.inverse_transform_target(np.array([scaled_pred]))[0])

            # Apply empirical sanity clamp (stock price rarely jumps > 7% in a single day)
            max_drift = curr_price * 0.07
            pred_price = np.clip(pred_price, curr_price - max_drift, curr_price + max_drift)

            # 3. 95% Confidence Interval widening with horizon: sigma * sqrt(step) * 1.96
            margin = 1.96 * dollar_sigma * np.sqrt(step)
            lower = max(0.01, pred_price - margin)
            upper = pred_price + margin

            # 4. Compute expected day-over-day return
            pct_change = ((pred_price - curr_price) / (curr_price + 1e-10)) * 100.0

            forecast_prices.append(round(pred_price, 2))
            lower_bounds.append(round(lower, 2))
            upper_bounds.append(round(upper, 2))
            pct_changes.append(round(pct_change, 2))

            # 5. Autoregressive roll forward: update buffer
            curr_price = pred_price
            # Roll sequence window forward by 1 timestep
            new_step_features = curr_tab.copy()
            # Update target close feature (index 3 in feature matrix corresponds to 'Close')
            new_step_features[0, 3] = scaled_pred
            curr_seq = np.roll(curr_seq, shift=-1, axis=1)
            curr_seq[0, -1, :] = new_step_features[0]
            curr_tab = new_step_features

        df_forecast = pd.DataFrame(
            {
                "Date": forecast_dates,
                "Predicted_Price": forecast_prices,
                "Lower_95": lower_bounds,
                "Upper_95": upper_bounds,
                "Day_Change_Pct": pct_changes,
            }
        )
        return df_forecast

    @staticmethod
    def _generate_future_business_days(days: int) -> List[str]:
        """Generate upcoming weekday calendar dates formatted as YYYY-MM-DD."""
        future_dates: List[str] = []
        current = datetime.now()
        while len(future_dates) < days:
            current += timedelta(days=1)
            # Monday = 0, Friday = 4, Saturday = 5, Sunday = 6
            if current.weekday() < 5:
                future_dates.append(current.strftime("%Y-%m-%d"))
        return future_dates
