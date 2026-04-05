"""
Tests for Temporal Feature Engineering
=========================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.temporal_features import TemporalFeatureEngineer


@pytest.fixture(scope="module")
def sample_data():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "tenure_months": rng.uniform(1, 60, n),
        "monthly_charges": rng.uniform(50, 500, n),
        "login_frequency_30d": rng.uniform(0, 50, n),
        "login_frequency_90d": rng.uniform(0, 150, n),
        "support_tickets_last_3m": rng.integers(0, 10, n),
        "support_tickets_total": rng.integers(0, 50, n),
        "days_since_last_login": rng.uniform(0, 90, n),
        "days_since_last_support": rng.uniform(0, 365, n),
        "feature_adoption_rate": rng.uniform(0, 1, n),
        "failed_payments_3m": rng.integers(0, 5, n),
        "overage_charges_3m": rng.uniform(0, 200, n),
        "contract_renewal_days_remaining": rng.uniform(0, 365, n),
    })


class TestTemporalFeatureEngineer:

    def test_fit_transform_returns_dataframe(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_data)

    def test_engagement_velocity_computed(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert "engagement_velocity" in result.columns
        assert "engagement_acceleration" in result.columns
        assert "is_engagement_declining" in result.columns

    def test_support_features_computed(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert "support_velocity" in result.columns
        assert "support_intensity" in result.columns

    def test_lifecycle_stages_valid(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert "lifecycle_stage" in result.columns
        assert result["lifecycle_stage"].min() >= 0
        assert result["lifecycle_stage"].max() <= 5

    def test_binary_flags_are_binary(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        binary_cols = [
            "is_engagement_declining", "is_engagement_surging",
            "is_support_escalating", "is_overdue_login",
            "is_onboarding", "is_renewal_imminent",
            "is_payment_troubled",
        ]
        for col in binary_cols:
            if col in result.columns:
                assert set(result[col].unique()).issubset({0, 1}), f"{col} not binary"

    def test_decay_features_bounded(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        for col in ["login_recency_decay", "support_recency_decay"]:
            if col in result.columns:
                assert result[col].min() >= 0
                assert result[col].max() <= 1

    def test_payment_health_bounded(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert result["payment_health_score"].min() >= 0
        assert result["payment_health_score"].max() <= 1

    def test_renewal_urgency_bounded(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result = tfe.fit_transform(sample_data)
        assert result["renewal_urgency"].min() >= 0
        assert result["renewal_urgency"].max() <= 1

    def test_transform_same_as_fit_transform(self, sample_data):
        tfe = TemporalFeatureEngineer()
        result1 = tfe.fit_transform(sample_data)
        result2 = tfe.transform(sample_data)
        pd.testing.assert_frame_equal(result1, result2)
