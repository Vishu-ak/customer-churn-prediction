"""
Tests for FastAPI Prediction Endpoint
=======================================
Tests covering:
  - Schema validation (valid and invalid requests)
  - Pydantic model construction
  - Risk tier assignment logic
  - Health check endpoint
  - Batch prediction request structure
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.serving.schemas import (
    CustomerFeatures,
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ContractType,
    PaymentMethod,
    PlanTier,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_features() -> dict:
    return {
        "tenure_months": 24,
        "monthly_charges": 299.99,
        "total_charges": 7199.76,
        "contract_type": "Month-to-Month",
        "payment_method": "Credit Card",
        "plan_tier": "Growth",
        "login_frequency_30d": 8,
        "login_frequency_90d": 22,
        "feature_adoption_rate": 0.45,
        "avg_session_duration_min": 12.5,
        "days_since_last_login": 5,
        "support_tickets_last_3m": 1,
        "support_tickets_total": 3,
        "days_since_last_support": 45.0,
        "num_products_used": 3,
        "active_users_count": 7,
        "seats_used": 8,
        "seats_total": 10,
        "overage_charges_3m": 0.0,
        "failed_payments_3m": 0,
        "contract_renewal_days_remaining": 15.0,
        "nps_score": 7.5,
        "industry": "Technology",
        "company_size": "11-50",
        "acquisition_channel": "Referral",
    }


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestCustomerFeatures:

    def test_valid_features_constructs_model(self, valid_features):
        features = CustomerFeatures(**valid_features)
        assert features.tenure_months == 24
        assert features.monthly_charges == 299.99
        assert features.contract_type == ContractType.month_to_month

    def test_adoption_rate_out_of_range_raises(self, valid_features):
        valid_features["feature_adoption_rate"] = 1.5  # > 1.0
        with pytest.raises(ValidationError):
            CustomerFeatures(**valid_features)

    def test_negative_monthly_charges_raises(self, valid_features):
        valid_features["monthly_charges"] = -10.0
        with pytest.raises(ValidationError):
            CustomerFeatures(**valid_features)

    def test_nps_out_of_range_raises(self, valid_features):
        valid_features["nps_score"] = 11.0  # > 10
        with pytest.raises(ValidationError):
            CustomerFeatures(**valid_features)

    def test_seats_used_exceeds_total_raises(self, valid_features):
        valid_features["seats_used"] = 15
        valid_features["seats_total"] = 10  # used > total
        with pytest.raises(ValidationError):
            CustomerFeatures(**valid_features)

    def test_optional_fields_have_defaults(self, valid_features):
        """Optional fields should accept None or defaults without error."""
        data = {k: v for k, v in valid_features.items()}
        data.pop("nps_score", None)
        data.pop("company_size", None)
        data.pop("acquisition_channel", None)
        data.pop("avg_session_duration_min", None)  # remove so default is used
        features = CustomerFeatures(**data)
        assert features.nps_score is None
        assert features.avg_session_duration_min == 0.0  # default value

    def test_tenure_upper_bound(self, valid_features):
        valid_features["tenure_months"] = 200  # > 120
        with pytest.raises(ValidationError):
            CustomerFeatures(**valid_features)


class TestPredictionRequest:

    def test_valid_prediction_request(self, valid_features):
        req = PredictionRequest(
            customer_id="CUST_001",
            features=CustomerFeatures(**valid_features),
            model_version="v1.0.0",
            return_explanation=False,
        )
        assert req.customer_id == "CUST_001"
        assert req.model_version == "v1.0.0"

    def test_default_model_version_is_latest(self, valid_features):
        req = PredictionRequest(
            customer_id="CUST_002",
            features=CustomerFeatures(**valid_features),
        )
        assert req.model_version == "latest"

    def test_return_explanation_defaults_false(self, valid_features):
        req = PredictionRequest(
            customer_id="CUST_003",
            features=CustomerFeatures(**valid_features),
        )
        assert req.return_explanation is False


# ---------------------------------------------------------------------------
# Risk tier tests
# ---------------------------------------------------------------------------

class TestPredictionResponse:

    def test_low_risk_tier(self):
        resp = PredictionResponse.from_probability(
            customer_id="C001", probability=0.10, model_version="v1.0.0"
        )
        assert resp.risk_tier == "low"
        assert resp.churn_prediction is False

    def test_medium_risk_tier(self):
        resp = PredictionResponse.from_probability(
            customer_id="C002", probability=0.35, model_version="v1.0.0"
        )
        assert resp.risk_tier == "medium"
        assert resp.churn_prediction is False

    def test_high_risk_tier(self):
        resp = PredictionResponse.from_probability(
            customer_id="C003", probability=0.65, model_version="v1.0.0"
        )
        assert resp.risk_tier == "high"
        assert resp.churn_prediction is True

    def test_critical_risk_tier(self):
        resp = PredictionResponse.from_probability(
            customer_id="C004", probability=0.90, model_version="v1.0.0"
        )
        assert resp.risk_tier == "critical"
        assert resp.churn_prediction is True

    def test_probability_rounded_to_4_decimals(self):
        resp = PredictionResponse.from_probability(
            customer_id="C005", probability=0.123456789, model_version="v1.0.0"
        )
        assert resp.churn_probability == 0.1235

    def test_probability_bounds(self):
        """Probability should be in [0, 1] from the response."""
        resp = PredictionResponse.from_probability(
            customer_id="C006", probability=0.0, model_version="v1.0.0"
        )
        assert 0.0 <= resp.churn_probability <= 1.0

    def test_threshold_affects_prediction(self):
        prob = 0.45
        resp_default = PredictionResponse.from_probability(
            customer_id="C007", probability=prob, threshold=0.5, model_version="v1.0.0"
        )
        resp_low = PredictionResponse.from_probability(
            customer_id="C007", probability=prob, threshold=0.3, model_version="v1.0.0"
        )
        assert resp_default.churn_prediction is False
        assert resp_low.churn_prediction is True


# ---------------------------------------------------------------------------
# Batch prediction schema
# ---------------------------------------------------------------------------

class TestBatchPredictionRequest:

    def test_valid_batch_request(self, valid_features):
        batch = BatchPredictionRequest(
            customers=[
                PredictionRequest(
                    customer_id=f"CUST_{i:03d}",
                    features=CustomerFeatures(**valid_features),
                )
                for i in range(5)
            ]
        )
        assert len(batch.customers) == 5

    def test_batch_requires_at_least_one_customer(self, valid_features):
        with pytest.raises(ValidationError):
            BatchPredictionRequest(customers=[])


# ---------------------------------------------------------------------------
# Health response schema
# ---------------------------------------------------------------------------

class TestHealthResponse:

    def test_health_response_construction(self):
        resp = HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version="v1.0.0",
            uptime_seconds=42.5,
        )
        assert resp.status == "healthy"
        assert resp.model_loaded is True
        assert resp.uptime_seconds == 42.5
