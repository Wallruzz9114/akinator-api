# Akinator API

> Walk-forward validated stock direction prediction via a FastAPI + XGBoost pipeline.
> Works across asset classes — equities, forex, crypto, indices — with no API key required.

---

## Quick Start

```bash
# Clone and run with Docker (fastest)
cd akinator-api
docker compose up --build
# API is live at http://localhost:8000/docs

# Or run locally with Python + Poetry
poetry install --no-root
poetry run uvicorn app.main:app --reload

# Or run offline (no internet needed)
MOCK_DATA=true poetry run uvicorn app.main:app --reload
```

---

## What This Is

Akinator API is a REST service that fetches live market data, engineers technical features, and predicts directional price movement using XGBoost with honest out-of-sample validation. It trains a fresh model on every request using the latest available data, returning a prediction alongside transparent accuracy metrics.

---

## Live Example

**TSLA — 10-bar horizon:**

```json
{
  "symbol": "TSLA",
  "direction": "DOWN",
  "confidence": 0.9839,
  "horizon_bars": 10,
  "oos_accuracy": 0.6259,
  "top_features": {
    "atr_14": 0.1359,
    "rsi_14": 0.1316,
    "volatility_10": 0.1183,
    "volume_ratio": 0.1148,
    "lag_ret_2": 0.1074
  },
  "train_samples": 585,
  "test_samples": 147
}
```

Reading this:

- The model predicts TSLA will be **lower in 10 trading days**, with **98.4% confidence**
- That prediction was validated: on 147 days the model never saw during training, it was **correct 62.6% of the time**
- The strongest signal was **ATR** (volatility/sizing) followed by **RSI** (momentum)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        HTTP Request                             │
│              GET /predict?symbol=TSLA&horizon=10                │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI Router                              │
│                   routers/predict.py                            │
│                                                                 │
│  • Validates query parameters (symbol, horizon 1–30)            │
│  • Routes to service layer                                      │
│  • Maps exceptions to HTTP error codes                          │
│  • Serializes response via Pydantic schema                      │
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
┌─────────────────┐ ┌──────────────┐ ┌───────────────────┐
│   data.py       │ │ features.py  │ │  predictor.py     │
│                 │ │              │ │                   │
│ Step 1: Fetch   │ │ Step 2:      │ │ Step 3: Train     │
│ OHLCV data      │ │ Engineer     │ │ + Validate        │
│                 │ │ Features     │ │ + Predict         │
│ • yfinance pull │ │ • Lag returns│ │ • 80/20 split     │
│ • 3yr lookback  │ │ • RSI 14     │ │ • XGBoost on 80%  │
│ • GBM fallback  │ │ • ATR 14     │ │ • OOS eval on 20% │
│   if offline    │ │ • Volatility │ │ • Retrain on 100% │
│                 │ │ • Vol ratio  │ │ • Live prediction │
│                 │ │ • Target var │ │ • Confidence gate │
└─────────────────┘ └──────────────┘ └───────────────────┘
              │              │              │
              └──────────────┴──────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PredictResponse                              │
│                   models/schemas.py                             │
│                                                                 │
│  direction | confidence | oos_accuracy | top_features | ...     │
└─────────────────────────────────────────────────────────────────┘
```

---

## The Pipeline — Step by Step

### Step 1 — Data Fetch (`services/data.py`)

```
yfinance.Ticker("TSLA").history(period="3y", interval="1d")
```

Pulls 3 years of daily OHLCV (Open, High, Low, Close, Volume) bars from Yahoo Finance. Uses `auto_adjust=True` so prices are split and dividend adjusted — essential for clean return calculations.

If Yahoo Finance is unavailable (network restrictions, rate limiting), the service automatically falls back to **Geometric Brownian Motion** synthetic data. GBM is seeded from the ticker symbol name, making it deterministic — the same symbol always produces the same synthetic series.

---

### Step 2 — Feature Engineering (`services/features.py`)

Raw price data is transformed into a matrix of predictive signals:

| Feature                     | Formula                                      | What it captures                          |
| --------------------------- | -------------------------------------------- | ----------------------------------------- |
| `lag_ret_1` ... `lag_ret_5` | `ln(close_t / close_{t-1})` shifted 1-5 bars | Short-term momentum and mean-reversion    |
| `rsi_14`                    | Wilder's RSI, 14-period                      | Overbought/oversold momentum oscillator   |
| `atr_14`                    | Average True Range / close price             | Normalized volatility for position sizing |
| `volatility_10`             | Rolling 10-bar std of log returns            | Regime detection — trending vs ranging    |
| `volume_ratio`              | today's volume / 20-day avg volume           | Unusual activity signal                   |
| `target`                    | `1 if close[t+horizon] > close[t]`           | Binary classification label               |

The target variable is constructed by shifting the close price forward by `horizon` bars — so predicting 10 bars ahead means `target = 1` if the price is higher 10 trading days from now. This forward shift means the last `horizon` rows are dropped (no future data available), preventing lookahead bias.

---

### Step 3 — Walk-Forward Validation + Prediction (`services/predictor.py`)

This is the critical step that separates honest ML from demo ML.

**Most financial ML demos are broken.** They train and evaluate on the same data, producing inflated accuracy metrics that collapse in live trading. This pipeline uses a strict walk-forward split:

```
Full history (732 bars after feature engineering)
│
├── IN-SAMPLE  (80% = 585 bars) ──── Model A trains here only
│                                     Never sees the test set
│
└── OUT-OF-SAMPLE (20% = 147 bars) ── Model A evaluated here
                                       These bars were never seen
                                       during training
                                       oos_accuracy = honest metric
```

**Two models are trained per request:**

1. **OOS Model** — trained on 80%, evaluated on 20%. Produces the `oos_accuracy` field. This is the validation number.

2. **Live Model** — trained on 100% of history. Produces the actual prediction on the most recent bar. Using all available data for the live signal maximizes information while the OOS evaluation already confirmed the approach is sound.

**Confidence thresholding:**

```
prob_up = model.predict_proba(latest_bar)[1]

if prob_up >= 0.55:   → direction = "UP",   confidence = prob_up
if prob_down >= 0.55: → direction = "DOWN",  confidence = prob_down
else:                 → direction = "NEUTRAL"  (no trade)
```

A signal below 55% probability doesn't get issued — forcing a prediction when the model is uncertain is how you generate losing trades.

---

## Project Structure

```
akinator-api/
│
├── app/
│   ├── main.py                  # FastAPI app, middleware, router registration
│   ├── config.py                # All settings via environment variables
│   │
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response shapes → Swagger docs
│   │
│   ├── services/
│   │   ├── data.py              # yfinance fetch + GBM synthetic fallback
│   │   ├── features.py          # RSI, ATR, lags, volatility, volume, target
│   │   └── predictor.py         # XGBoost walk-forward train + OOS eval + live signal
│   │
│   └── routers/
│       └── predict.py           # GET /predict?symbol=&horizon=
│
├── Dockerfile                   # Multi-stage build (builder + lean runtime)
├── docker-compose.yml           # Local dev: docker compose up --build
├── pyproject.toml               # Poetry dependency manifest
└── poetry.lock                  # Fully pinned dependency tree
```

---

## Prerequisites

| Dependency                                                 | Version | Required for                                         |
| ---------------------------------------------------------- | ------- | ---------------------------------------------------- |
| [Python](https://www.python.org/downloads/)                | 3.11+   | Running locally                                      |
| [Poetry](https://python-poetry.org/docs/#installation)     | 1.8+    | Dependency management                                |
| [Docker](https://docs.docker.com/get-docker/)              | 20.10+  | Running via container                                |
| [Docker Compose](https://docs.docker.com/compose/install/) | 2.0+    | Running via container (included with Docker Desktop) |

> **Note:** You only need Python + Poetry **or** Docker — not both. Docker is the quickest way to get running without installing Python dependencies locally.

### Python Dependencies (managed by Poetry)

| Package           | Purpose                                   |
| ----------------- | ----------------------------------------- |
| FastAPI           | Web framework and API routing             |
| Uvicorn           | ASGI server                               |
| yfinance          | Yahoo Finance market data                 |
| XGBoost           | Gradient-boosted tree classifier          |
| scikit-learn      | Accuracy scoring and ML utilities         |
| pandas            | Data manipulation and feature engineering |
| numpy             | Numerical computations                    |
| pydantic-settings | Configuration via environment variables   |

---

## Running Locally

```bash
# 1. Install dependencies
poetry install --no-root

# 2. Run with live market data
poetry run uvicorn app.main:app --reload

# 3. Run with synthetic data (offline / demo)
MOCK_DATA=true poetry run uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## Running with Docker

```bash
docker compose up --build
```

No Python or Poetry installation required. The multi-stage Dockerfile keeps the runtime image lean by separating the build environment from the production layer.

---

## Configuration

All parameters are overridable via environment variables — no code changes needed:

| Variable               | Default | Description                                 |
| ---------------------- | ------- | ------------------------------------------- |
| `LOOKBACK_DAYS`        | `1095`  | Days of history to pull (3 years)           |
| `TRAIN_RATIO`          | `0.80`  | In-sample / out-of-sample split             |
| `CONFIDENCE_THRESHOLD` | `0.55`  | Minimum probability to issue UP/DOWN signal |
| `XGB_N_ESTIMATORS`     | `300`   | XGBoost tree count                          |
| `XGB_MAX_DEPTH`        | `4`     | Max tree depth (controls overfitting)       |
| `XGB_LEARNING_RATE`    | `0.05`  | Shrinkage rate                              |
| `N_LAGS`               | `5`     | Number of lagged return features            |
| `MOCK_DATA`            | `false` | Set `true` to force synthetic GBM data      |

---

## API Reference

### `GET /predict`

| Parameter | Type    | Required | Default | Description                                    |
| --------- | ------- | -------- | ------- | ---------------------------------------------- |
| `symbol`  | string  | Yes      | —       | Ticker symbol (AAPL, EURUSD=X, BTC-USD, ^GSPC) |
| `horizon` | integer | No       | 5       | Forward bars to predict (1-30)                 |

**Response:**

| Field           | Type                | Description                               |
| --------------- | ------------------- | ----------------------------------------- |
| `symbol`        | string              | Normalized ticker                         |
| `direction`     | UP / DOWN / NEUTRAL | Predicted price direction                 |
| `confidence`    | float [0-1]         | Model probability for predicted direction |
| `horizon_bars`  | integer             | Forward bar count used                    |
| `oos_accuracy`  | float [0-1]         | Accuracy on held-out 20% test set         |
| `top_features`  | dict                | Top 5 XGBoost feature importances         |
| `train_samples` | integer             | Rows used for training                    |
| `test_samples`  | integer             | Rows in OOS validation set                |

### `GET /health`

Returns `{"status": "ok"}` — used by Docker health checks and load balancers.

---
