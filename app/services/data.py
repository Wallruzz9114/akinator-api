# =============================================================================
# data.py — Data fetching layer
#
# Pulls OHLCV data from Yahoo Finance via yfinance.
# No API key required. Works for stocks (AAPL), forex (EURUSD=X),
# crypto (BTC-USD), and indices (^GSPC).
#
# MOCK MODE: If yfinance is unavailable (network blocked, rate-limited,
# or MOCK_DATA=true env var set), falls back to synthetic GBM data so the
# full ML pipeline can still be demonstrated offline.
# =============================================================================

import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from app.config import settings

logger = logging.getLogger(__name__)


def _generate_synthetic_ohlcv(symbol: str, n_days: int = 800) -> pd.DataFrame:
    """
    Generates realistic synthetic OHLCV data using Geometric Brownian Motion.

    symbol is used to seed the RNG — same ticker always produces the same
    synthetic series, which keeps demo outputs deterministic.
    """
    logger.warning(
        f"[MOCK MODE] yfinance unavailable — generating synthetic GBM data for '{symbol}'. "
        "Live deployment will use real market data."
    )

    seed = sum(ord(c) for c in symbol)
    rng = np.random.default_rng(seed)

    # GBM parameters (calibrated to realistic daily equity behaviour)
    mu    = 0.0003   # daily drift  (~8% annualised)
    sigma = 0.012    # daily vol    (~19% annualised)
    S0    = 150.0    # starting price

    returns = rng.normal(mu, sigma, size=n_days)
    close   = S0 * np.exp(np.cumsum(returns))

    daily_range = close * rng.uniform(0.005, 0.025, size=n_days)
    high   = close + daily_range * rng.uniform(0.3, 0.7, size=n_days)
    low    = close - daily_range * rng.uniform(0.3, 0.7, size=n_days)
    open_  = low + (high - low) * rng.uniform(0.2, 0.8, size=n_days)
    volume = rng.integers(5_000_000, 50_000_000, size=n_days).astype(float)

    dates = pd.bdate_range(end=datetime.utcnow(), periods=n_days)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def fetch_ohlcv(symbol: str) -> pd.DataFrame:
    """
    Download daily OHLCV bars for `symbol` going back LOOKBACK_DAYS.

    Returns a clean DataFrame with columns: open, high, low, close, volume.

    Falls back to synthetic GBM data if yfinance fails.
    Raises ValueError if data is too sparse to be useful.
    """
    # Forced mock mode — useful for offline demos and CI
    if os.getenv("MOCK_DATA", "false").lower() == "true":
        return _generate_synthetic_ohlcv(symbol, n_days=settings.LOOKBACK_DAYS)

    end_date   = datetime.utcnow()
    start_date = end_date - timedelta(days=settings.LOOKBACK_DAYS)

    logger.info(f"Fetching {symbol} | {start_date.date()} -> {end_date.date()}")

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
        )
    except Exception as exc:
        logger.warning(f"yfinance error ({exc}) -- falling back to synthetic data")
        return _generate_synthetic_ohlcv(symbol, n_days=settings.LOOKBACK_DAYS)

    if df.empty:
        logger.warning(f"Empty response for '{symbol}' -- falling back to synthetic data")
        return _generate_synthetic_ohlcv(symbol, n_days=settings.LOOKBACK_DAYS)

    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.dropna(inplace=True)

    if len(df) < 100:
        raise ValueError(
            f"Only {len(df)} rows for '{symbol}' -- need at least 100. "
            "Try a more liquid symbol or increase LOOKBACK_DAYS."
        )

    logger.info(f"Fetched {len(df)} rows for {symbol}")
    return df
