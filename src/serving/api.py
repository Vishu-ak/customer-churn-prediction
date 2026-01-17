"""
FastAPI Prediction Service
===========================
Serves churn predictions via a REST API with:
  - Single and batch prediction endpoints
  - Health checks and model metadata
  - Automatic request/response validation via Pydantic
  - OpenAPI documentation at /docs
  - Model versioning support

Run with:
  uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
  or:
  make serve
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .model_registry import ModelRegistry
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

_registry: Optional[ModelRegistry] = None
_start_time: float = time.time()
_registry_dir: str = "models/registry/"


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model registry on startup."""
    global _registry
    logger.info("Loading model registry from %s ...", _registry_dir)
    _registry = ModelRegistry(registry_dir=_registry_dir)

    # Eagerly load latest model into cache
    try:
        _registry.load("latest")
        logger.info("Churn model loaded successfully.")
    except Exception as exc:
        logger.warning("No model found in registry: %s", exc)

    yield

    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production ML API for predicting SaaS customer churn probability.\n\n"
        "Provides real-time single and batch predictions powered by a stacking "
        "ensemble of XGBoost, Random Forest, and Logistic Regression.\n\n"
        "All predictions include a risk tier (low / medium / high / critical) and "
        "optional SHAP-based explanation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _get_registry() -> ModelRegistry:
    if _registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model registry not initialized.",
        )
    return _registry


def _features_to_dataframe(features) -> pd.DataFrame:
    """Convert a CustomerFeatures pydantic model to a single-row DataFrame."""
    data = features.dict()
    # Replace None with NaN
    for k, v in data.items():
        if v is None:
            data[k] = np.nan
        elif hasattr(v, "value"):  # Enum → string
            data[k] = v.value
    return pd.DataFrame([data])


def _run_inference(customer_id: str, features, model_version: str) -> PredictionResponse:
    """Execute the full inference pipeline for one customer."""
    registry = _get_registry()

    try:
        artifacts = registry.load(model_version)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )

    model = artifacts["model"]
    preprocessor = artifacts.get("preprocessor")
    feature_engineer = artifacts.get("feature_engineer")
    resolved_version = artifacts["version"]

    # Build feature DataFrame
    df = _features_to_dataframe(features)

    # Feature engineering
    if feature_engineer is not None:
        try:
            df = feature_engineer.transform(df)
        except Exception as exc:
            logger.warning("Feature engineering failed: %s", exc)

    # Preprocessing
    if preprocessor is not None:
        try:
            X, _ = preprocessor.transform(df)
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X, columns=preprocessor.get_feature_names())
        except Exception as exc:
            logger.warning("Preprocessing failed, using raw features: %s", exc)
            X = df
    else:
        X = df

    # Prediction
    try:
        proba = float(model.predict_proba(X)[0, 1])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )

    return PredictionResponse.from_probability(
        customer_id=customer_id,
        probability=proba,
        model_version=resolved_version,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """
    Check API health and model load status.

    Returns service status, uptime, and whether a model is loaded.
    """
    registry = _get_registry()
    latest = registry.get_latest_version()
    return HealthResponse(
        status="healthy",
        model_loaded=latest is not None,
        model_version=latest or "none",
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.get("/models", tags=["models"])
async def list_models() -> Dict:
    """List all registered model versions and their metadata."""
    registry = _get_registry()
    return {"versions": registry.list_versions()}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["predictions"],
    summary="Single customer churn prediction",
)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict churn probability for a single customer.

    Returns a churn probability (0–1), binary prediction, risk tier,
    and optionally top SHAP feature contributions.

    **Risk tiers:**
    - `low`: < 25% churn probability
    - `medium`: 25–50%
    - `high`: 50–75%
    - `critical`: > 75%
    """
    return _run_inference(
        customer_id=request.customer_id,
        features=request.features,
        model_version=request.model_version or "latest",
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["predictions"],
    summary="Batch churn predictions",
)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Predict churn probability for up to 10,000 customers in a single call.

    Processes all customers using the same model version for consistency.
    """
    predictions: List[PredictionResponse] = []
    model_version = request.model_version or "latest"

    for customer_req in request.customers:
        pred = _run_inference(
            customer_id=customer_req.customer_id,
            features=customer_req.features,
            model_version=model_version,
        )
        predictions.append(pred)

    high_risk = sum(1 for p in predictions if p.risk_tier in ("high", "critical"))
    critical = sum(1 for p in predictions if p.risk_tier == "critical")

    return BatchPredictionResponse(
        predictions=predictions,
        total=len(predictions),
        high_risk_count=high_risk,
        critical_risk_count=critical,
        model_version=predictions[0].model_version if predictions else model_version,
    )


@app.get(
    "/models/{version}/metadata",
    tags=["models"],
    summary="Get model version metadata",
)
async def get_model_metadata(version: str) -> Dict:
    """Return metadata (metrics, params, registration date) for a model version."""
    registry = _get_registry()
    try:
        artifacts = registry.load(version)
        return artifacts.get("metadata", {})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
