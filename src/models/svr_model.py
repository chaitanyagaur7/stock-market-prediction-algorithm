"""
Support Vector Regression (SVR) forecaster using Radial Basis Function (RBF) kernel.
Reference: Patel et al. (2015) - Structural risk minimization for non-linear stock movement.
"""

from typing import Optional
import numpy as np
from sklearn.svm import SVR
from src.models.base import BaseForecaster
from src.utils.logger import get_logger

logger = get_logger("SVRModel")


class SVRForecaster(BaseForecaster):
    """Support Vector Regressor with RBF kernel and epsilon-insensitive loss tube."""

    def __init__(
        self,
        kernel: str = "rbf",
        c_param: float = 10.0,
        epsilon: float = 0.05,
        gamma: str = "scale",
    ):
        super().__init__(name="Support_Vector_Regression")
        self.kernel = kernel
        self.c_param = c_param
        self.epsilon = epsilon
        self.gamma = gamma
        self.model = SVR(
            kernel=self.kernel,
            C=self.c_param,
            epsilon=self.epsilon,
            gamma=self.gamma,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "SVRForecaster":
        """
        Fit SVR model.
        Args:
            X: 2D array of tabular features (samples, features).
            y: 1D array of scaled target prices.
        """
        if X.ndim != 2:
            raise ValueError(f"SVR expects 2D tabular features, got shape {X.shape}.")
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(
            f"Fitted {self.name} (kernel={self.kernel}, C={self.c_param}, eps={self.epsilon})."
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate SVR predictions."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {X.shape}.")
        return self.model.predict(X)
