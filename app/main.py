# =============================================================================
# main.py — FastAPI application entry point
#
# Wires together:
#   - App metadata (title, description, version) → shown in Swagger UI
#   - Routers (predict)
#   - Health check endpoint
#   - Structured logging
#
# Run locally:  poetry run uvicorn app.main:app --reload
# Run in Docker: handled by CMD in Dockerfile
# =============================================================================

import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.routers import predict

# Configure logging once at the top level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── App definition ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Akinator Demo API",
    description=(
        "## Walk-Forward Validated Stock Direction Prediction\n\n"
        "A simplified public slice of the Akinator algorithmic trading system. "
        "Fetches live market data, engineers features (RSI, ATR, lagged returns), "
        "and predicts directional bias using XGBoost with honest OOS validation.\n\n"
        "### Key design principles\n"
        "- **No data leakage**: model is trained only on the in-sample 80% window\n"
        "- **OOS accuracy**: the metric shown is computed on the held-out 20%\n"
        "- **Confidence thresholding**: signals below 55% confidence return NEUTRAL\n\n"
        "Try it at `/docs` → `GET /predict?symbol=AAPL&horizon=5`"
    ),
    version="1.0.0",
    contact={"name": "SkyHigh Holdings Ltd.", "email": "benedict@skyhigh.ca"},
    license_info={"name": "Private"},
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc alternative
)


# ── CORS — allow all origins for demo purposes ────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Adds X-Process-Time header so we can see model latency in browser."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.3f}s"
    return response


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(predict.router)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"], summary="Health check")
async def health():
    """Returns 200 OK — used by Docker health check and load balancers."""
    return {"status": "ok", "service": "akinator-api"}


# ── Root redirect to docs ─────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    """Redirect bare root to the Swagger UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")
