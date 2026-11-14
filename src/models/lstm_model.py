"""
Deep Long Short-Term Memory (LSTM) recurrent neural network for temporal sequence modeling.
Reference: Fischer & Krauss (2018) - Deep learning with LSTM for financial market predictions.
"""

from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.models.base import BaseForecaster
from src.utils.logger import get_logger

logger = get_logger("LSTMModel")


class _PyTorchLSTMModule(nn.Module):
    """Internal PyTorch recurrent architecture."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_length, input_dim)
        lstm_out, _ = self.lstm(x)
        # Take the representation from the last sequence step
        last_step = lstm_out[:, -1, :]
        h = self.relu(self.fc1(last_step))
        h = self.dropout(h)
        pred = self.out(h)
        return pred.squeeze(-1)


class LSTMForecaster(BaseForecaster):
    """Deep LSTM forecaster with mini-batch Adam optimization and early stopping."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.005,
        epochs: int = 45,
        batch_size: int = 32,
        patience: int = 8,
    ):
        super().__init__(name="Deep_LSTM")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.module: Optional[_PyTorchLSTMModule] = None
        self.loss_history: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "LSTMForecaster":
        """
        Train LSTM on 3D sequence tensors.
        Args:
            X: 3D numpy array of shape (samples, lookback_window, features).
            y: 1D numpy array of scaled targets.
        """
        if X.ndim != 3:
            raise ValueError(f"LSTMForecaster expects 3D sequence array, got shape {X.shape}.")

        samples, seq_len, input_dim = X.shape
        self.module = _PyTorchLSTMModule(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.module.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        self.loss_history = []
        best_loss = float("inf")
        patience_counter = 0

        self.module.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.module(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item() * len(batch_y)

            avg_loss = epoch_loss / samples
            self.loss_history.append(avg_loss)

            # Early stopping check
            if avg_loss < best_loss - 1e-5:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping triggered at epoch {epoch}. Best MSE: {best_loss:.6f}")
                    break

        self.is_fitted = True
        logger.info(f"Fitted {self.name} for {len(self.loss_history)} epochs. Final MSE: {self.loss_history[-1]:.6f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate LSTM sequence predictions."""
        if not self.is_fitted or self.module is None:
            raise RuntimeError(f"{self.name} is not fitted yet.")
        if X.ndim != 3:
            raise ValueError(f"Expected 3D sequence array, got shape {X.shape}.")

        self.module.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
            preds = self.module(X_tensor).cpu().numpy()

        return preds.flatten()
