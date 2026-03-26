# =============================================================================
# config.py — Application settings
# Uses pydantic-settings so every value can be overridden via environment
# variable (useful when running inside Docker).
# =============================================================================

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # How many calendar days of history to pull from yfinance
    LOOKBACK_DAYS: int = 365 * 3          # 3 years of daily data

    # Fraction of data used for training (rest = OOS test set)
    TRAIN_RATIO: float = 0.80

    # Minimum confidence (model probability) to return a signal
    CONFIDENCE_THRESHOLD: float = 0.55

    # XGBoost hyperparameters — tuned for tabular financial data
    XGB_N_ESTIMATORS: int = 300
    XGB_MAX_DEPTH: int = 4
    XGB_LEARNING_RATE: float = 0.05
    XGB_SUBSAMPLE: float = 0.8
    XGB_COLSAMPLE: float = 0.8

    # Number of lag features to compute (e.g. 5 = returns at t-1 … t-5)
    N_LAGS: int = 5

    class Config:
        env_file = ".env"          # optional .env file for local dev
        env_file_encoding = "utf-8"


# Singleton — import this everywhere instead of re-instantiating
settings = Settings()
