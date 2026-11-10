"""
Regularized Linear Regression model for linear trend and drift capture.
Reference: Zhang (2003) - Linear component extraction.
"""

from typing import Optional
import numpy as np
from sklearn.linear_model import Ridge, ElasticNet
from src.models.base import BaseForecaster
from src.utils.logger import get_logger

logger = get_logger("LinearModel")


class RegularizedLinearForecaster(BaseForecaster):
    """L2-regularized linear model (Ridge) to capture persistent drift without overfitting."""

    def __init__(self, alpha: float = 1.0, model_type: str = "ridge"):
        super().__init__(name="Ridge_Regression")
        self.alpha = alpha
        self.model_type = model_type.lower()
        if self.model_type == "elasticnet":
            self.model = ElasticNet(alpha=alpha, l1_ratio=0.5, random_state=42, max_iter=2000)
        else:
            self.model = Ridge(alpha=alpha, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "RegularizedLinearForecaster":
        """
        Fit linear estimator.
        Args:
            X: 2D array of tabular features (samples, features).
            y: 1D array of target values.
        """
        if X.ndim != 2:
            raise ValueError(f"LinearForecaster expects 2D input array, got shape {X.shape}.")
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(f"Fitted {self.name} with alpha={self.alpha}.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {X.shape}.")
        return self.model.predict(X)
