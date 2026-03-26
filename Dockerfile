# =============================================================================
# Dockerfile — Multi-stage build for the Akinator Demo API
#
# Stage 1 (builder): Installs Poetry + resolves dependencies into a venv
# Stage 2 (runtime): Copies only the venv + app code — no build tools
#
# Result: a lean ~500 MB image (vs 1.5GB+ if we installed everything at runtime)
# =============================================================================

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Install Poetry (pinned version for reproducibility)
ENV POETRY_VERSION=1.8.2 \
    POETRY_HOME=/opt/poetry \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1

RUN pip install --no-cache-dir "poetry==$POETRY_VERSION"

WORKDIR /app

# Copy dependency files first — Docker caches this layer until they change
COPY pyproject.toml poetry.lock* ./

# Install all dependencies into .venv inside /app
RUN /opt/poetry/bin/poetry install --only=main --no-root


# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy the pre-built venv from builder
COPY --from=builder /app/.venv /app/.venv

# Copy application source
COPY app/ ./app/

# Make the venv's Python the default
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Expose the port uvicorn will listen on
EXPOSE 8000

# Health check — Docker will mark container unhealthy if this fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Run uvicorn with:
#   --host 0.0.0.0    → accept connections from outside the container
#   --workers 1       → single worker (demo; scale up for production)
#   --access-log      → log every request
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--access-log"]
