"""
Support Vector Regression (SVR) forecaster using Radial Basis Function (RBF) kernel.
Reference: Patel et al. (2015) - Structural risk minimization for non-linear stock movement.
"""

import os
from typing import Optional
import numpy as np
from src.models.base import BaseForecaster
from src.utils.logger import get_logger

logger = get_logger("SVRModel")

_USE_SKLEARN_SVR = False
if os.getenv("USE_SKLEARN", "1") != "0":
    try:
        from sklearn.svm import SVR
        _USE_SKLEARN_SVR = True
    except Exception:
        _USE_SKLEARN_SVR = False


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
        self.X_train_ = None
        self.alpha_ = None
        self.gamma_val_ = 0.1

        if _USE_SKLEARN_SVR:
            self.model = SVR(
                kernel=self.kernel,
                C=self.c_param,
                epsilon=self.epsilon,
                gamma=self.gamma,
            )
        else:
            self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "SVRForecaster":
        """Fit SVR / RBF-kernel estimator."""
        if X.ndim != 2:
            raise ValueError(f"SVR expects 2D tabular features, got shape {X.shape}.")

        if _USE_SKLEARN_SVR and self.model is not None:
            self.model.fit(X, y)
        else:
            # Analytical RBF Kernel Ridge fallback in pure NumPy
            self.X_train_ = X.copy()
            d = X.shape[1]
            var_x = np.var(X)
            self.gamma_val_ = 1.0 / (d * var_x) if var_x > 0 else 0.1

            dists = np.sum(X**2, axis=1)[:, np.newaxis] + np.sum(X**2, axis=1) - 2 * np.dot(X, X.T)
            K = np.exp(-self.gamma_val_ * np.maximum(0.0, dists))

            lam = 1.0 / max(0.01, self.c_param)
            reg_eye = lam * np.eye(len(X))
            self.alpha_ = np.linalg.solve(K + reg_eye, y)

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

        if _USE_SKLEARN_SVR and self.model is not None:
            return self.model.predict(X)
        else:
            dists = (
                np.sum(X**2, axis=1)[:, np.newaxis]
                + np.sum(self.X_train_**2, axis=1)
                - 2 * np.dot(X, self.X_train_.T)
            )
            K_test = np.exp(-self.gamma_val_ * np.maximum(0.0, dists))
            return np.dot(K_test, self.alpha_)
