"""
Regularized Linear Regression model for linear trend and drift capture.
Reference: Zhang (2003) - Linear component extraction.
"""

import os
from typing import Optional
import numpy as np
from src.models.base import BaseForecaster
from src.utils.logger import get_logger

logger = get_logger("LinearModel")

_USE_SKLEARN_RIDGE = False
if os.getenv("USE_SKLEARN", "1") != "0":
    try:
        from sklearn.linear_model import Ridge, ElasticNet
        _USE_SKLEARN_RIDGE = True
    except Exception:
        _USE_SKLEARN_RIDGE = False


class RegularizedLinearForecaster(BaseForecaster):
    """L2-regularized linear model (Ridge) to capture persistent drift without overfitting."""

    def __init__(self, alpha: float = 1.0, model_type: str = "ridge"):
        super().__init__(name="Ridge_Regression")
        self.alpha = alpha
        self.model_type = model_type.lower()
        self.weights_ = None
        self.intercept_ = 0.0

        if _USE_SKLEARN_RIDGE:
            if self.model_type == "elasticnet":
                self.model = ElasticNet(alpha=alpha, l1_ratio=0.5, random_state=42, max_iter=2000)
            else:
                self.model = Ridge(alpha=alpha, random_state=42)
        else:
            self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "RegularizedLinearForecaster":
        """Fit linear estimator."""
        if X.ndim != 2:
            raise ValueError(f"LinearForecaster expects 2D input array, got shape {X.shape}.")

        if _USE_SKLEARN_RIDGE and self.model is not None:
            self.model.fit(X, y)
        else:
            # Closed-form analytical Ridge regression in pure NumPy
            X_b = np.column_stack([np.ones(len(X)), X])
            d = X_b.shape[1]
            reg_eye = self.alpha * np.eye(d)
            reg_eye[0, 0] = 0.0
            theta = np.linalg.solve(X_b.T @ X_b + reg_eye, X_b.T @ y)
            self.intercept_ = float(theta[0])
            self.weights_ = theta[1:]

        self.is_fitted = True
        logger.info(f"Fitted {self.name} with alpha={self.alpha}.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {X.shape}.")

        if _USE_SKLEARN_RIDGE and self.model is not None:
            return self.model.predict(X)
        else:
            return np.dot(X, self.weights_) + self.intercept_
