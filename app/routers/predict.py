# =============================================================================
# routers/predict.py — The /predict endpoint
#
# GET /predict?symbol=AAPL&horizon=5
#
# FastAPI automatically:
#   - validates query params against type annotations
#   - serializes PredictResponse to JSON
#   - generates OpenAPI docs at /docs
# =============================================================================

import logging
from fastapi import APIRouter, HTTPException, Query

from app.models.schemas import PredictResponse
from app.services.data import fetch_ohlcv
from app.services.features import build_features
from app.services.predictor import train_and_predict

logger = logging.getLogger(__name__)

# APIRouter groups related endpoints — main.py includes this router
router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.get(
    "",
    response_model=PredictResponse,
    summary="Predict price direction",
    description=(
        "Fetches historical OHLCV data, engineers features (RSI, ATR, lagged returns), "
        "trains an XGBoost classifier using walk-forward validation, and returns a "
        "directional prediction for the next `horizon` bars.\n\n"
        "**OOS accuracy** is computed on a held-out 20% test window — not on training data. "
        "This is the honest metric the Akinator production system uses to gate live deployment."
    ),
)
async def predict(
    symbol: str = Query(
        ...,
        description=(
            "Ticker symbol. Examples: `AAPL` (stock), `EURUSD=X` (forex), "
            "`BTC-USD` (crypto), `^GSPC` (S&P 500 index)"
        ),
        example="AAPL",
    ),
    horizon: int = Query(
        default=5,
        ge=1,
        le=30,
        description="Forward bars to predict (1–30). Default is 5 trading days.",
    ),
) -> PredictResponse:
    """
    Full pipeline in one request:
      1. Fetch OHLCV data from Yahoo Finance
      2. Engineer features
      3. Walk-forward train + evaluate
      4. Generate live prediction
    """
    logger.info(f"Prediction request: symbol={symbol}, horizon={horizon}")

    try:
        # Step 1 — Pull data
        ohlcv = fetch_ohlcv(symbol)

        # Step 2 — Build feature matrix (includes target column)
        feature_df = build_features(ohlcv, horizon=horizon)

        # Step 3 — Train, evaluate OOS, generate signal
        result = train_and_predict(feature_df, horizon=horizon)

    except ValueError as exc:
        # User-facing errors (bad symbol, insufficient data)
        raise HTTPException(status_code=422, detail=str(exc))

    except Exception as exc:
        # Unexpected errors — log full trace, return 500
        logger.exception(f"Unexpected error for {symbol}: {exc}")
        raise HTTPException(status_code=500, detail="Internal prediction error")

    return PredictResponse(symbol=symbol.upper(), horizon_bars=horizon, **result)
