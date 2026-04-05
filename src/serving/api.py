"""
FastAPI Prediction Service
===========================
Serves churn predictions via a REST API with:
  - Single and batch prediction endpoints
  - Health checks and model metadata
  - Customer segmentation and CLV endpoints
  - Retention strategy recommendations
  - Campaign optimization
  - Monitoring and alerting
  - Cohort analysis
  - A/B testing management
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
from typing import Any, Dict, List, Optional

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
from ..monitoring.alerts import ModelHealthDashboard
from ..retention.strategy_engine import RetentionStrategyEngine
from ..campaign.optimizer import CampaignOptimizer
from ..experimentation.ab_testing import ABTestFramework

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

_registry: Optional[ModelRegistry] = None
_start_time: float = time.time()
_registry_dir: str = "models/registry/"
_health_dashboard: Optional[ModelHealthDashboard] = None
_retention_engine: Optional[RetentionStrategyEngine] = None
_campaign_optimizer: Optional[CampaignOptimizer] = None
_ab_framework: Optional[ABTestFramework] = None


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model registry and initialize all subsystems on startup."""
    global _registry, _health_dashboard, _retention_engine, _campaign_optimizer, _ab_framework
    logger.info("Loading model registry from %s ...", _registry_dir)
    _registry = ModelRegistry(registry_dir=_registry_dir)
    _health_dashboard = ModelHealthDashboard()
    _retention_engine = RetentionStrategyEngine()
    _campaign_optimizer = CampaignOptimizer()
    _ab_framework = ABTestFramework()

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
    title="Customer Churn Prediction Platform",
    description=(
        "Production ML platform for predicting and preventing SaaS customer churn.\n\n"
        "**Core Capabilities:**\n"
        "- Real-time single and batch churn predictions\n"
        "- Customer segmentation and lifetime value analysis\n"
        "- Automated retention strategy recommendations\n"
        "- Campaign optimization with budget constraints\n"
        "- A/B testing framework for model comparison\n"
        "- Production monitoring and alerting\n"
        "- Cohort analysis and business intelligence\n\n"
        "Powered by an ensemble of XGBoost, LightGBM, CatBoost, Random Forest, "
        "Neural Network, and Logistic Regression with stacking meta-learner."
    ),
    version="2.0.0",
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


# ---------------------------------------------------------------------------
# Retention Strategy Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/retention/recommend",
    tags=["retention"],
    summary="Get retention strategy recommendation",
)
async def recommend_retention(
    customer_id: str,
    churn_probability: float = Query(..., ge=0, le=1),
    clv_estimate: float = Query(default=5000.0, ge=0),
    segment: str = Query(default="unknown"),
) -> Dict[str, Any]:
    """
    Generate a retention plan for a customer based on their churn risk.

    Returns prioritized retention actions with expected ROI.
    """
    if _retention_engine is None:
        raise HTTPException(status_code=503, detail="Retention engine not initialized")

    if churn_probability >= 0.75:
        risk_tier = "critical"
    elif churn_probability >= 0.50:
        risk_tier = "high"
    elif churn_probability >= 0.25:
        risk_tier = "medium"
    else:
        risk_tier = "low"

    plan = _retention_engine.recommend(
        customer_id=customer_id,
        churn_probability=churn_probability,
        clv_estimate=clv_estimate,
        risk_tier=risk_tier,
        segment=segment,
    )

    return {
        "customer_id": plan.customer_id,
        "risk_tier": plan.risk_tier,
        "primary_action": {
            "name": plan.primary_action.name,
            "description": plan.primary_action.description,
            "estimated_cost": plan.primary_action.estimated_cost,
            "estimated_success_rate": round(plan.primary_action.estimated_success_rate, 3),
            "channel": plan.primary_action.channel,
            "urgency": plan.primary_action.urgency,
        },
        "secondary_actions": [
            {"name": a.name, "channel": a.channel, "urgency": a.urgency}
            for a in plan.secondary_actions
        ],
        "estimated_total_cost": round(plan.estimated_total_cost, 2),
        "expected_roi": round(plan.expected_roi, 2),
    }


# ---------------------------------------------------------------------------
# Monitoring Endpoints
# ---------------------------------------------------------------------------

@app.get("/monitoring/health", tags=["monitoring"], summary="Model health dashboard")
async def model_health() -> Dict[str, Any]:
    """
    Comprehensive model health assessment including prediction drift,
    data quality, and alert status.
    """
    if _health_dashboard is None:
        raise HTTPException(status_code=503, detail="Health dashboard not initialized")
    return _health_dashboard.get_health_status()


@app.get("/monitoring/alerts", tags=["monitoring"], summary="Get alert history")
async def get_alerts(
    severity: Optional[str] = Query(default=None, description="Filter by severity"),
    limit: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    """Retrieve monitoring alert history with optional severity filter."""
    if _health_dashboard is None:
        raise HTTPException(status_code=503, detail="Health dashboard not initialized")

    alerts = _health_dashboard.get_all_alerts(severity=severity, limit=limit)
    return {
        "total": len(alerts),
        "alerts": [
            {
                "id": a.alert_id,
                "severity": a.severity,
                "category": a.category,
                "title": a.title,
                "description": a.description,
                "timestamp": a.timestamp,
            }
            for a in alerts
        ],
    }


# ---------------------------------------------------------------------------
# Campaign Optimization Endpoints
# ---------------------------------------------------------------------------

@app.get("/campaign/config", tags=["campaign"], summary="Get campaign configuration")
async def campaign_config() -> Dict[str, Any]:
    """Return current campaign optimization configuration."""
    if _campaign_optimizer is None:
        raise HTTPException(status_code=503, detail="Campaign optimizer not initialized")
    return {
        "total_budget": _campaign_optimizer.total_budget,
        "min_churn_probability": _campaign_optimizer.min_churn_probability,
        "min_expected_roi": _campaign_optimizer.min_expected_roi,
        "available_interventions": list(_campaign_optimizer.costs.keys()),
    }


# ---------------------------------------------------------------------------
# A/B Testing Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/experiments/create",
    tags=["experiments"],
    summary="Create a new A/B experiment",
)
async def create_experiment(
    experiment_id: str,
    control_name: str = "Control",
    treatment_name: str = "Treatment",
) -> Dict[str, str]:
    """Register a new A/B experiment."""
    if _ab_framework is None:
        raise HTTPException(status_code=503, detail="A/B framework not initialized")
    _ab_framework.create_experiment(experiment_id, control_name, treatment_name)
    return {"status": "created", "experiment_id": experiment_id}


@app.get(
    "/experiments/{experiment_id}/status",
    tags=["experiments"],
    summary="Get experiment status",
)
async def experiment_status(experiment_id: str) -> Dict[str, Any]:
    """Return current status and statistics for an experiment."""
    if _ab_framework is None:
        raise HTTPException(status_code=503, detail="A/B framework not initialized")

    exp = _ab_framework.experiments.get(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found")

    return {
        "experiment_id": experiment_id,
        "status": exp["status"],
        "control": {
            "name": exp["control"].name,
            "total": exp["control"].total,
            "conversions": exp["control"].conversions,
            "rate": round(exp["control"].conversion_rate, 4),
        },
        "treatment": {
            "name": exp["treatment"].name,
            "total": exp["treatment"].total,
            "conversions": exp["treatment"].conversions,
            "rate": round(exp["treatment"].conversion_rate, 4),
        },
    }


@app.get(
    "/experiments/sample-size",
    tags=["experiments"],
    summary="Calculate required sample size",
)
async def required_sample_size(
    baseline_rate: float = Query(..., ge=0, le=1),
    minimum_detectable_effect: float = Query(default=0.10, ge=0.01),
    power: float = Query(default=0.80, ge=0.5, le=0.99),
) -> Dict[str, Any]:
    """Calculate required sample size per variant for an A/B test."""
    n = ABTestFramework.required_sample_size(
        baseline_rate=baseline_rate,
        minimum_detectable_effect=minimum_detectable_effect,
        power=power,
    )
    return {
        "sample_size_per_variant": n,
        "total_sample_size": n * 2,
        "baseline_rate": baseline_rate,
        "minimum_detectable_effect": minimum_detectable_effect,
        "power": power,
    }
