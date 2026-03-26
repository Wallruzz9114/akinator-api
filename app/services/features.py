# =============================================================================
# features.py — Feature engineering pipeline
#
# Computes technical indicators and lagged returns that the XGBoost model
# uses to predict price direction.  All calculations are vectorized with
# pandas/numpy — no TA-Lib dependency required.
#
# Features produced:
#   - lag_ret_1 … lag_ret_N  : log returns at t-1, t-2, … t-N
#   - rsi_14                  : 14-period Relative Strength Index
#   - atr_14                  : 14-period Average True Range (normalized)
#   - volatility_10           : 10-bar rolling std of log returns
#   - volume_ratio            : today's volume / 20-day avg volume
#   - target                  : 1 if close[t+horizon] > close[t] else 0
# =============================================================================

import numpy as np
import pandas as pd

from app.config import settings


def _log_returns(close: pd.Series) -> pd.Series:
    """Simple log-return series: ln(close_t / close_{t-1})"""
    return np.log(close / close.shift(1))


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's RSI.
    Returns values in [0, 100]; oversold < 30, overbought > 70.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder smoothing (equivalent to EWM with alpha=1/period)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range, normalized by close price so it's scale-independent.
    This is the same sizing input used in the full Akinator system.
    """
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    # Normalize: express as % of price so it's comparable across symbols
    return atr / close


def build_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Takes raw OHLCV DataFrame and returns a feature matrix ready for XGBoost.

    Parameters
    ----------
    df      : Raw OHLCV DataFrame (from data.fetch_ohlcv)
    horizon : Forward bars to predict (e.g. 5 = 5 trading days ahead)

    Returns
    -------
    DataFrame with all feature columns + 'target' column, NaNs dropped.
    """
    feat = pd.DataFrame(index=df.index)

    log_ret = _log_returns(df["close"])

    # --- Lagged returns (momentum / mean-reversion signals) ---
    for lag in range(1, settings.N_LAGS + 1):
        feat[f"lag_ret_{lag}"] = log_ret.shift(lag)

    # --- RSI: momentum oscillator ---
    feat["rsi_14"] = _rsi(df["close"], period=14)

    # --- ATR: volatility / risk sizing (normalized) ---
    feat["atr_14"] = _atr(df["high"], df["low"], df["close"], period=14)

    # --- Rolling volatility ---
    feat["volatility_10"] = log_ret.rolling(10).std()

    # --- Volume ratio: unusual volume is often a regime signal ---
    vol_ma = df["volume"].rolling(20).mean()
    feat["volume_ratio"] = df["volume"] / vol_ma.replace(0, np.nan)

    # --- Target: 1 if price is higher `horizon` bars ahead, else 0 ---
    # shift(-horizon) aligns future close with current features
    future_close = df["close"].shift(-horizon)
    feat["target"] = (future_close > df["close"]).astype(int)

    # Drop NaNs introduced by lags, rolling windows, and the forward shift
    feat.dropna(inplace=True)

    return feat


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Returns all feature column names (everything except 'target')."""
    return [c for c in df.columns if c != "target"]
