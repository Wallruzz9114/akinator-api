# =============================================================================
# schemas.py — Pydantic models for request validation and response shaping.
# FastAPI uses these automatically to generate OpenAPI (Swagger) docs.
# =============================================================================

from pydantic import BaseModel, Field
from typing import Literal


class PredictResponse(BaseModel):
    """
    What the /predict endpoint returns.
    Every field is documented so Swagger shows rich tooltips.
    """

    symbol: str = Field(
        ...,
        description="Ticker symbol that was analyzed (e.g. AAPL, EURUSD=X)"
    )

    direction: Literal["UP", "DOWN", "NEUTRAL"] = Field(
        ...,
        description=(
            "Predicted price direction for the next `horizon` bars. "
            "'NEUTRAL' means model confidence fell below the threshold."
        )
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model probability for the predicted direction (0–1)"
    )

    horizon_bars: int = Field(
        ...,
        description="Number of forward bars the prediction covers"
    )

    oos_accuracy: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Out-of-sample accuracy on the held-out 20% test set. "
            "This is the honest metric — trained only on the 80% in-sample window."
        )
    )

    top_features: dict[str, float] = Field(
        ...,
        description="Top 5 feature importances from the XGBoost model"
    )

    train_samples: int = Field(
        ...,
        description="Number of rows used to train the model"
    )

    test_samples: int = Field(
        ...,
        description="Number of rows in the OOS test set"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "symbol": "AAPL",
                "direction": "UP",
                "confidence": 0.63,
                "horizon_bars": 5,
                "oos_accuracy": 0.58,
                "top_features": {
                    "rsi_14": 0.21,
                    "atr_14": 0.18,
                    "lag_ret_1": 0.17,
                    "lag_ret_2": 0.14,
                    "volatility_10": 0.11,
                },
                "train_samples": 540,
                "test_samples": 136,
            }
        }
    }
