# ============================================================
# Customer Churn Prediction — Production Docker Image
# ============================================================
# Multi-stage build: builder installs all Python deps,
# runtime image is lean and contains only what's needed to serve.
#
# Build:  docker build -f docker/Dockerfile -t churn-prediction:latest .
# Run:    docker run -p 8000:8000 churn-prediction:latest
# ============================================================

# ---- Stage 1: Base image ----
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---- Stage 2: Builder ----
FROM base AS builder

WORKDIR /build

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --prefix=/install -r requirements.txt

# ---- Stage 3: Runtime ----
FROM base AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy source code
COPY src/ src/
COPY config/ config/
COPY scripts/ scripts/

# Create necessary directories
RUN mkdir -p \
    data/raw \
    data/processed \
    models/registry \
    reports/plots \
    logs

# Non-root user for security
RUN useradd --create-home --shell /bin/bash app && \
    chown -R app:app /app
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose API port
EXPOSE 8000

# Default command: serve the FastAPI prediction API
CMD ["uvicorn", "src.serving.api:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--log-level", "info"]
