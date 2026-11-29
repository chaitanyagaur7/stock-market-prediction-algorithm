"""
Financial market data ingestion module using yfinance.
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import yfinance as yf
from src.utils.logger import get_logger

logger = get_logger("DataFetcher")


class MarketDataFetcher:
    """Fetches and standardizes historical market price series from Yahoo Finance."""

    SECTOR_MAPPINGS: Dict[str, List[str]] = {
        "Technology": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AMD", "INTC", "CRM"],
        "Finance": ["JPM", "BAC", "WFC", "C", "GS", "MS", "V", "MA", "AXP", "BLK"],
        "Healthcare": ["JNJ", "PFE", "MRK", "ABBV", "ABT", "UNH", "LLY", "TMO", "DHR", "BMY"],
        "Consumer": ["KO", "PEP", "PG", "WMT", "COST", "MCD", "NKE", "SBUX", "DIS", "HD"],
        "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "OXY", "PSX", "BP", "VLO", "MPC"],
        "Indices": ["^GSPC", "^DJI", "^IXIC", "^NSEI", "^BSESN", "^FTSE", "^N225"]
    }

    def __init__(self, default_period: str = "2y"):
        self.default_period = default_period

    def fetch_history(self, symbol: str, period: Optional[str] = None) -> pd.DataFrame:
        """
        Download historical OHLCV data for a ticker symbol.

        Args:
            symbol: Ticker symbol (e.g., 'MSFT', 'AAPL').
            period: Time horizon (e.g., '6mo', '1y', '2y', '5y', 'max').

        Returns:
            pd.DataFrame: Cleaned DataFrame with standardized OHLCV columns.
        """
        period = period or self.default_period
        logger.info(f"Fetching historical data for {symbol} (period={period})...")

        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, auto_adjust=True)

            if df.empty:
                # Fallback to yf.download
                df = yf.download(symbol, period=period, progress=False)

            if df.empty:
                raise ValueError(f"No historical price data returned for symbol '{symbol}'.")

            # Flatten MultiIndex columns if returned by yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]

            # Standardize column names
            df.columns = [str(c).capitalize() for c in df.columns]

            required_cols = ["Open", "High", "Low", "Close", "Volume"]
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Missing required price columns: {missing}")

            # Strip timezones for clean time-series indexing
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            # Sort chronologically and drop zero/negative prices
            df = df.sort_index()
            df = df[df["Close"] > 0]
            df = df.dropna(subset=required_cols)

            logger.info(f"Successfully loaded {len(df)} records for {symbol}.")
            return df[required_cols]

        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            raise

    def fetch_ticker_metadata(self, symbol: str) -> Dict[str, str]:
        """Fetch general company profile and metadata."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            market_cap_raw = info.get("marketCap")
            if market_cap_raw:
                if market_cap_raw >= 1e12:
                    mcap_str = f"${market_cap_raw / 1e12:.2f}T"
                elif market_cap_raw >= 1e9:
                    mcap_str = f"${market_cap_raw / 1e9:.2f}B"
                elif market_cap_raw >= 1e6:
                    mcap_str = f"${market_cap_raw / 1e6:.2f}M"
                else:
                    mcap_str = f"${market_cap_raw:,.0f}"
            else:
                mcap_str = "N/A"

            return {
                "name": info.get("shortName") or info.get("longName") or symbol,
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "currency": info.get("currency", "USD"),
                "market_cap": mcap_str,
                "summary": info.get("longBusinessSummary", "No company summary available.")
            }
        except Exception as e:
            logger.warning(f"Could not load metadata for {symbol}: {e}")
            return {
                "name": symbol,
                "sector": "N/A",
                "industry": "N/A",
                "currency": "USD",
                "market_cap": "N/A",
                "summary": ""
            }

    @classmethod
    def get_sectors(cls) -> Dict[str, List[str]]:
        """Return predefined sector mappings."""
        return cls.SECTOR_MAPPINGS
