# =============================================================================
# predictor.py — Model training and prediction
#
# Walk-forward validation design:
#   1. Split feature matrix 80/20 (in-sample / out-of-sample)
#   2. Train XGBoost classifier on in-sample window ONLY
#   3. Evaluate accuracy on OOS window (the honest number)
#   4. Re-train on ALL data (full history) to generate the live prediction
#      for the next bar — this is what gets returned in the API response.
#
# This mirrors the Akinator production approach: validate honestly on OOS,
# then use all available data for live signal generation.
# =============================================================================

import logging

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

from app.config import settings
from app.services.features import get_feature_columns

logger = logging.getLogger(__name__)


def _build_xgb() -> XGBClassifier:
    """Factory for a consistently configured XGBoost classifier."""
    return XGBClassifier(
        n_estimators=settings.XGB_N_ESTIMATORS,
        max_depth=settings.XGB_MAX_DEPTH,
        learning_rate=settings.XGB_LEARNING_RATE,
        subsample=settings.XGB_SUBSAMPLE,
        colsample_bytree=settings.XGB_COLSAMPLE,
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,          # use all CPU cores
        verbosity=0,        # silence XGBoost output
    )


def train_and_predict(
    feature_df: pd.DataFrame,
    horizon: int,
) -> dict:
    """
    Full walk-forward pipeline.

    Parameters
    ----------
    feature_df : Output of features.build_features()
    horizon    : Forward bar count (same value used to build the target)

    Returns
    -------
    dict with keys: direction, confidence, oos_accuracy, top_features,
                    train_samples, test_samples
    """
    feature_cols = get_feature_columns(feature_df)
    X = feature_df[feature_cols].values
    y = feature_df["target"].values

    n = len(X)
    split = int(n * settings.TRAIN_RATIO)

    # ── Step 1: Walk-forward OOS evaluation ──────────────────────────────────
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    logger.info(f"Training on {split} samples, evaluating on {n - split} OOS samples")

    oos_model = _build_xgb()
    oos_model.fit(X_train, y_train)

    y_pred_oos = oos_model.predict(X_test)
    oos_accuracy = float(accuracy_score(y_test, y_pred_oos))

    logger.info(f"OOS accuracy: {oos_accuracy:.3f}")

    # ── Step 2: Live model — train on ALL data ────────────────────────────────
    live_model = _build_xgb()
    live_model.fit(X, y)

    # Predict on the latest row (most recent bar)
    latest_features = X[-1].reshape(1, -1)
    prob_up = float(live_model.predict_proba(latest_features)[0][1])
    prob_down = 1.0 - prob_up

    # Apply confidence threshold — below it, return NEUTRAL
    if prob_up >= settings.CONFIDENCE_THRESHOLD:
        direction = "UP"
        confidence = prob_up
    elif prob_down >= settings.CONFIDENCE_THRESHOLD:
        direction = "DOWN"
        confidence = prob_down
    else:
        direction = "NEUTRAL"
        confidence = max(prob_up, prob_down)

    # ── Step 3: Top feature importances ──────────────────────────────────────
    importances = live_model.feature_importances_
    importance_map = dict(zip(feature_cols, importances.tolist()))
    top_features = dict(
        sorted(importance_map.items(), key=lambda x: x[1], reverse=True)[:5]
    )

    return {
        "direction": direction,
        "confidence": round(confidence, 4),
        "oos_accuracy": round(oos_accuracy, 4),
        "top_features": {k: round(v, 4) for k, v in top_features.items()},
        "train_samples": split,
        "test_samples": n - split,
    }
