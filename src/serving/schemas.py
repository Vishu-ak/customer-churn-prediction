"""
Pydantic Request / Response Schemas
=====================================
Type-safe request and response models for the FastAPI prediction endpoint.
All fields include descriptions for automatic OpenAPI documentation generation.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ContractType(str, Enum):
    month_to_month = "Month-to-Month"
    one_year = "One Year"
    two_year = "Two Year"


class PaymentMethod(str, Enum):
    credit_card = "Credit Card"
    bank_transfer = "Bank Transfer"
    electronic_check = "Electronic Check"
    mailed_check = "Mailed Check"


class PlanTier(str, Enum):
    starter = "Starter"
    growth = "Growth"
    professional = "Professional"
    enterprise = "Enterprise"


class CompanySize(str, Enum):
    micro = "1-10"
    small = "11-50"
    medium = "51-200"
    large = "201-1000"
    enterprise = "1000+"


class AcquisitionChannel(str, Enum):
    organic = "Organic"
    paid_search = "Paid Search"
    referral = "Referral"
    direct = "Direct"
    partner = "Partner"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class CustomerFeatures(BaseModel):
    """Feature set for a single customer prediction."""

    # Core subscription data
    tenure_months: float = Field(..., ge=0, le=120, description="Months since signup")
    monthly_charges: float = Field(..., ge=0, description="Current monthly billing amount (USD)")
    total_charges: float = Field(..., ge=0, description="Total lifetime charges (USD)")
    contract_type: ContractType = Field(..., description="Contract commitment type")
    payment_method: PaymentMethod = Field(..., description="Payment method")
    plan_tier: PlanTier = Field(..., description="Current subscription plan tier")

    # Usage signals
    login_frequency_30d: float = Field(..., ge=0, description="Login events in past 30 days")
    login_frequency_90d: float = Field(..., ge=0, description="Login events in past 90 days")
    feature_adoption_rate: float = Field(..., ge=0.0, le=1.0, description="Fraction of features used (0-1)")
    avg_session_duration_min: float = Field(default=0.0, ge=0, description="Average session length in minutes")
    days_since_last_login: float = Field(..., ge=0, description="Days since most recent login")

    # Support signals
    support_tickets_last_3m: int = Field(default=0, ge=0, description="Support tickets in past 3 months")
    support_tickets_total: int = Field(default=0, ge=0, description="Total support tickets ever")
    days_since_last_support: float = Field(default=365.0, ge=0, description="Days since last support ticket")

    # Product usage
    num_products_used: int = Field(default=1, ge=0, description="Number of product modules in use")
    active_users_count: int = Field(default=1, ge=1, description="Active users in past 30 days")
    seats_used: int = Field(default=1, ge=0, description="Seats with activity in past 30 days")
    seats_total: int = Field(default=1, ge=1, description="Total licensed seats")

    # Financial signals
    overage_charges_3m: float = Field(default=0.0, ge=0, description="Overage charges in past 3 months (USD)")
    failed_payments_3m: int = Field(default=0, ge=0, description="Failed payment attempts in past 3 months")
    contract_renewal_days_remaining: float = Field(default=365.0, ge=0, description="Days until contract renewal")

    # Customer attributes
    nps_score: Optional[float] = Field(default=None, ge=0, le=10, description="NPS score (0-10)")
    industry: Optional[str] = Field(default="Technology", description="Customer industry vertical")
    company_size: Optional[CompanySize] = Field(default=None, description="Company headcount band")
    acquisition_channel: Optional[AcquisitionChannel] = Field(default=None)

    @model_validator(mode="after")
    def seats_used_le_total(self) -> "CustomerFeatures":
        if self.seats_used > self.seats_total:
            raise ValueError("seats_used cannot exceed seats_total")
        return self


class PredictionRequest(BaseModel):
    """Request body for a single-customer churn prediction."""

    customer_id: str = Field(..., description="Unique customer identifier")
    features: CustomerFeatures
    model_version: Optional[str] = Field(
        default="latest",
        description="Model version to use (e.g. 'v1.2.0' or 'latest')"
    )
    return_explanation: bool = Field(
        default=False,
        description="If True, include top feature contributions in response"
    )


class BatchPredictionRequest(BaseModel):
    """Request body for batch churn predictions."""

    customers: List[PredictionRequest] = Field(
        ..., min_items=1, max_items=10000,
        description="List of customer prediction requests"
    )
    model_version: Optional[str] = Field(default="latest")


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class FeatureContribution(BaseModel):
    """Single feature's contribution to a prediction."""
    feature: str
    value: float
    shap_value: float
    direction: str  # "increases_churn" | "decreases_churn"


class PredictionResponse(BaseModel):
    """Response for a single-customer churn prediction."""

    customer_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: bool
    risk_tier: str  # "low" | "medium" | "high" | "critical"
    model_version: str
    top_risk_factors: Optional[List[FeatureContribution]] = None

    @classmethod
    def from_probability(
        cls,
        customer_id: str,
        probability: float,
        threshold: float = 0.5,
        model_version: str = "v1.0.0",
        contributions: Optional[List[FeatureContribution]] = None,
    ) -> "PredictionResponse":
        """Construct response from raw probability."""
        if probability >= 0.75:
            risk_tier = "critical"
        elif probability >= 0.50:
            risk_tier = "high"
        elif probability >= 0.25:
            risk_tier = "medium"
        else:
            risk_tier = "low"

        return cls(
            customer_id=customer_id,
            churn_probability=round(probability, 4),
            churn_prediction=probability >= threshold,
            risk_tier=risk_tier,
            model_version=model_version,
            top_risk_factors=contributions,
        )


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""
    predictions: List[PredictionResponse]
    total: int
    high_risk_count: int
    critical_risk_count: int
    model_version: str


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
