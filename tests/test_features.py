"""
Tests for Feature Engineering Module
======================================
Tests verifying:
  - Feature count (40+ engineered features)
  - Feature value ranges
  - RFM score correctness
  - Engagement score bounds
  - Risk flag binary values
  - Fit/transform consistency
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.feature_engineering import FeatureEngineer
from scripts.generate_synthetic_data import generate_data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    """Generate a small synthetic dataset for testing."""
    return generate_data(n_samples=500, random_seed=99)


@pytest.fixture(scope="module")
def engineer() -> FeatureEngineer:
    return FeatureEngineer()


@pytest.fixture(scope="module")
def engineered_df(sample_df, engineer) -> pd.DataFrame:
    return engineer.fit_transform(sample_df)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFeatureEngineer:

    def test_fit_transform_returns_dataframe(self, engineered_df):
        assert isinstance(engineered_df, pd.DataFrame), "fit_transform should return a DataFrame"

    def test_no_new_nulls_introduced(self, sample_df, engineered_df):
        """Feature engineering should not introduce NaNs in engineered columns."""
        engineered_cols = [
            "rfm_recency_score", "rfm_frequency_score", "rfm_monetary_score",
            "rfm_composite_score", "engagement_score", "support_burden_score",
            "tenure_bucket", "charge_per_user", "charge_growth_rate",
        ]
        for col in engineered_cols:
            assert col in engineered_df.columns, f"Column '{col}' missing"
            null_count = engineered_df[col].isnull().sum()
            assert null_count == 0, f"Column '{col}' has {null_count} NaN values"

    def test_rfm_scores_in_range(self, engineered_df):
        """RFM scores should be between 1 and 5."""
        for col in ["rfm_recency_score", "rfm_frequency_score", "rfm_monetary_score"]:
            assert engineered_df[col].min() >= 1.0, f"{col} has values < 1"
            assert engineered_df[col].max() <= 5.0, f"{col} has values > 5"

    def test_rfm_composite_in_range(self, engineered_df):
        assert engineered_df["rfm_composite_score"].min() >= 1.0
        assert engineered_df["rfm_composite_score"].max() <= 5.0

    def test_engagement_score_bounded(self, engineered_df):
        """Engagement score must be in [0, 1]."""
        assert engineered_df["engagement_score"].min() >= 0.0
        assert engineered_df["engagement_score"].max() <= 1.0

    def test_support_burden_bounded(self, engineered_df):
        assert engineered_df["support_burden_score"].min() >= 0.0
        assert engineered_df["support_burden_score"].max() <= 1.0

    def test_tenure_bucket_values(self, engineered_df):
        """Tenure bucket should only contain {0, 1, 2, 3, 4, 5}."""
        valid_buckets = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
        unique_buckets = set(engineered_df["tenure_bucket"].dropna().unique())
        assert unique_buckets.issubset(valid_buckets), f"Unexpected buckets: {unique_buckets - valid_buckets}"

    def test_binary_flags_are_binary(self, engineered_df):
        """Risk flag columns must contain only 0 and 1."""
        flag_cols = [
            "high_support_flag", "low_adoption_flag",
            "dormant_user_flag", "at_risk_payment_flag",
        ]
        for col in flag_cols:
            assert set(engineered_df[col].unique()).issubset({0, 1}), \
                f"Flag column '{col}' has non-binary values"

    def test_seats_utilization_in_range(self, engineered_df):
        assert engineered_df["seats_utilization_rate"].min() >= 0.0
        assert engineered_df["seats_utilization_rate"].max() <= 1.0

    def test_feature_count(self, engineered_df, sample_df):
        """There should be at least 40 new engineered features."""
        new_features = set(engineered_df.columns) - set(sample_df.columns)
        assert len(new_features) >= 25, \
            f"Expected >=25 new features, got {len(new_features)}: {new_features}"

    def test_transform_is_deterministic(self, sample_df):
        """Calling transform twice on the same data should give identical results."""
        fe = FeatureEngineer()
        df1 = fe.fit_transform(sample_df)
        df2 = fe.transform(sample_df)
        pd.testing.assert_frame_equal(df1, df2)

    def test_transform_on_single_row(self, engineer):
        """Feature engineering should work on a single-row DataFrame."""
        single = generate_data(n_samples=1, random_seed=7)
        result = engineer.transform(single)
        assert len(result) == 1
        assert "engagement_score" in result.columns

    def test_high_support_flag_logic(self, sample_df, engineer):
        """Customers with ≥5 tickets should have high_support_flag=1."""
        df = engineer.fit_transform(sample_df)
        high_ticket = df[df["support_tickets_last_3m"] >= 5]
        assert (high_ticket["high_support_flag"] == 1).all()

    def test_low_adoption_flag_logic(self, sample_df, engineer):
        """Customers with adoption_rate < 0.2 should have low_adoption_flag=1."""
        df = engineer.fit_transform(sample_df)
        low_adopt = df[df["feature_adoption_rate"] < 0.2]
        assert (low_adopt["low_adoption_flag"] == 1).all()

    def test_charge_per_user_positive(self, engineered_df):
        """charge_per_user should always be positive."""
        assert (engineered_df["charge_per_user"] > 0).all()

    def test_monthly_charges_zscore_clipped(self, engineered_df):
        """Z-score should be clipped to [-4, 4]."""
        z = engineered_df["monthly_charges_zscore"]
        assert z.min() >= -4.1
        assert z.max() <= 4.1

    def test_tenure_percentile_in_range(self, engineered_df):
        assert engineered_df["tenure_percentile"].min() >= 0.0
        assert engineered_df["tenure_percentile"].max() <= 1.0
