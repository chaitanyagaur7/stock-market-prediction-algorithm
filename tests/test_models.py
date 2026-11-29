"""
Unit tests for Linear, SVR, Deep LSTM, and Hybrid Stacking Ensemble forecasters.
"""

import numpy as np
import pytest
from src.models.linear_model import RegularizedLinearForecaster
from src.models.svr_model import SVRForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.hybrid_ensemble import HybridStackingEnsemble


@pytest.fixture
def synthetic_tensors():
    np.random.seed(42)
    n_train = 60
    n_test = 20
    lookback = 10
    n_features = 8

    X_train_seq = np.random.uniform(0, 1, (n_train, lookback, n_features)).astype(np.float32)
    X_test_seq = np.random.uniform(0, 1, (n_test, lookback, n_features)).astype(np.float32)

    X_train_tab = X_train_seq[:, -1, :]
    X_test_tab = X_test_seq[:, -1, :]

    y_train = (np.mean(X_train_tab, axis=1) + np.random.normal(0, 0.05, n_train)).astype(np.float32)
    y_test = (np.mean(X_test_tab, axis=1) + np.random.normal(0, 0.05, n_test)).astype(np.float32)

    return X_train_seq, X_test_seq, X_train_tab, X_test_tab, y_train, y_test


def test_linear_forecaster(synthetic_tensors):
    _, _, X_train_tab, X_test_tab, y_train, y_test = synthetic_tensors
    model = RegularizedLinearForecaster(alpha=1.0)
    model.fit(X_train_tab, y_train)

    preds = model.predict(X_test_tab)
    assert len(preds) == len(y_test)
    metrics = model.evaluate(y_test, preds)
    assert "rmse" in metrics
    assert metrics["rmse"] > 0


def test_svr_forecaster(synthetic_tensors):
    _, _, X_train_tab, X_test_tab, y_train, y_test = synthetic_tensors
    model = SVRForecaster(kernel="rbf", c_param=5.0)
    model.fit(X_train_tab, y_train)

    preds = model.predict(X_test_tab)
    assert len(preds) == len(y_test)
    metrics = model.evaluate(y_test, preds)
    assert "r2" in metrics


def test_lstm_forecaster(synthetic_tensors):
    X_train_seq, X_test_seq, _, _, y_train, y_test = synthetic_tensors
    model = LSTMForecaster(hidden_dim=16, num_layers=1, epochs=5, batch_size=16)
    model.fit(X_train_seq, y_train)

    assert len(model.loss_history) >= 1
    preds = model.predict(X_test_seq)
    assert len(preds) == len(y_test)


def test_hybrid_stacking_ensemble(synthetic_tensors):
    X_train_seq, X_test_seq, X_train_tab, X_test_tab, y_train, y_test = synthetic_tensors
    hybrid = HybridStackingEnsemble(
        lstm_hidden_dim=16,
        lstm_num_layers=1,
        lstm_epochs=4,
        lstm_batch_size=16,
        meta_alpha=1.0,
    )
    hybrid.fit(X_train_seq, X_train_tab, y_train)

    assert hybrid.is_fitted
    assert "lstm" in hybrid.weights
    assert "svr" in hybrid.weights
    assert "linear" in hybrid.weights

    components = hybrid.predict_components(X_test_seq, X_test_tab)
    assert len(components["hybrid"]) == len(y_test)
    assert len(components["lstm"]) == len(y_test)
    assert len(components["svr"]) == len(y_test)
    assert len(components["linear"]) == len(y_test)
