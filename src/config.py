"""
Configuration loader and schema definition.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


@dataclass
class DataConfig:
    default_ticker: str = "MSFT"
    default_period: str = "2y"
    test_size: float = 0.2
    min_required_records: int = 120


@dataclass
class FeatureConfig:
    lookback_window: int = 30
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_period: int = 20
    bollinger_std_dev: float = 2.0
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    atr_period: int = 14


@dataclass
class ModelHyperparameters:
    # Linear model
    linear_alpha: float = 1.0
    # SVR model
    svr_kernel: str = "rbf"
    svr_c: float = 10.0
    svr_epsilon: float = 0.05
    svr_gamma: str = "scale"
    # LSTM model
    lstm_hidden_dim: int = 64
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 0.005
    lstm_epochs: int = 45
    lstm_batch_size: int = 32
    lstm_patience: int = 8
    # Hybrid ensemble
    hybrid_method: str = "stacking"
    hybrid_meta_alpha: float = 1.0


@dataclass
class BacktestConfig:
    initial_capital: float = 10000.0
    commission_bps: int = 10
    trading_threshold: float = 0.001


@dataclass
class SystemConfig:
    project_name: str = "Quantitative Stock Forecasting"
    version: str = "2.1.0"
    random_seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelHyperparameters = field(default_factory=ModelHyperparameters)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    @classmethod
    def from_yaml(cls, yaml_path: Optional[str] = None) -> "SystemConfig":
        """Load configuration from YAML file or return defaults if not found."""
        if yaml_path is None:
            default_path = Path(__file__).resolve().parent.parent / "configs" / "default_config.yaml"
            if default_path.exists():
                yaml_path = str(default_path)

        if yaml_path and Path(yaml_path).exists():
            with open(yaml_path, "r", encoding="utf-8") as f:
                raw_cfg: Dict[str, Any] = yaml.safe_load(f) or {}

            p_cfg = raw_cfg.get("project", {})
            d_cfg = raw_cfg.get("data", {})
            f_cfg = raw_cfg.get("features", {})
            m_cfg = raw_cfg.get("models", {})
            b_cfg = raw_cfg.get("backtest", {})

            lin = m_cfg.get("linear", {})
            svr = m_cfg.get("svr", {})
            lstm = m_cfg.get("lstm", {})
            hyb = m_cfg.get("hybrid", {})

            return cls(
                project_name=p_cfg.get("name", "Quantitative Stock Forecasting"),
                version=p_cfg.get("version", "2.1.0"),
                random_seed=p_cfg.get("random_seed", 42),
                data=DataConfig(
                    default_ticker=d_cfg.get("default_ticker", "MSFT"),
                    default_period=d_cfg.get("default_period", "2y"),
                    test_size=d_cfg.get("test_size", 0.2),
                    min_required_records=d_cfg.get("min_required_records", 120),
                ),
                features=FeatureConfig(
                    lookback_window=f_cfg.get("lookback_window", 30),
                    rsi_period=f_cfg.get("rsi_period", 14),
                    macd_fast=f_cfg.get("macd_fast", 12),
                    macd_slow=f_cfg.get("macd_slow", 26),
                    macd_signal=f_cfg.get("macd_signal", 9),
                    bollinger_period=f_cfg.get("bollinger_period", 20),
                    bollinger_std_dev=f_cfg.get("bollinger_std_dev", 2.0),
                    ema_fast=f_cfg.get("ema_fast", 20),
                    ema_mid=f_cfg.get("ema_mid", 50),
                    ema_slow=f_cfg.get("ema_slow", 200),
                    atr_period=f_cfg.get("atr_period", 14),
                ),
                models=ModelHyperparameters(
                    linear_alpha=lin.get("alpha", 1.0),
                    svr_kernel=svr.get("kernel", "rbf"),
                    svr_c=svr.get("c_param", 10.0),
                    svr_epsilon=svr.get("epsilon", 0.05),
                    svr_gamma=svr.get("gamma", "scale"),
                    lstm_hidden_dim=lstm.get("hidden_dim", 64),
                    lstm_num_layers=lstm.get("num_layers", 2),
                    lstm_dropout=lstm.get("dropout", 0.2),
                    lstm_learning_rate=lstm.get("learning_rate", 0.005),
                    lstm_epochs=lstm.get("epochs", 45),
                    lstm_batch_size=lstm.get("batch_size", 32),
                    lstm_patience=lstm.get("early_stopping_patience", 8),
                    hybrid_method=hyb.get("method", "stacking"),
                    hybrid_meta_alpha=hyb.get("meta_alpha", 1.0),
                ),
                backtest=BacktestConfig(
                    initial_capital=b_cfg.get("initial_capital", 10000.0),
                    commission_bps=b_cfg.get("commission_bps", 10),
                    trading_threshold=b_cfg.get("trading_threshold", 0.001),
                ),
            )

        return cls()
