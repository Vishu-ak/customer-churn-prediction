"""
Tests for Customer Lifetime Value Module
==========================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clv.lifetime_value import CLVPredictor


@pytest.fixture(scope="module")
def customer_data():
    rng = np.random.default_rng(42)
    n = 300
    tenure = rng.uniform(1, 60, n)
    monthly = rng.uniform(50, 500, n)
    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": monthly * tenure * rng.uniform(0.8, 1.2, n),
        "churn_probability": rng.uniform(0, 1, n),
        "customer_id": [f"CUST_{i:04d}" for i in range(n)],
    })


class TestCLVPredictor:

    def test_historical_clv_adds_columns(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        assert "historical_clv" in result.columns
        assert "clv_tier" in result.columns
        assert "projected_monthly_revenue" in result.columns

    def test_historical_clv_positive(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        assert (result["historical_clv"] > 0).all()

    def test_clv_tiers_valid(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        valid_tiers = {"platinum", "gold", "silver", "bronze"}
        assert set(result["clv_tier"].unique()).issubset(valid_tiers)

    def test_top_value_customers(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        top = predictor.get_top_value_customers(result, top_n=10)
        assert len(top) == 10
        assert top["historical_clv"].is_monotonic_decreasing

    def test_at_risk_high_value(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        at_risk = predictor.get_at_risk_high_value(
            result,
            clv_threshold=1000,
            churn_threshold=0.5,
        )
        for _, row in at_risk.iterrows():
            assert row["historical_clv"] >= 1000
            assert row["churn_probability"] >= 0.5

    def test_predictive_clv_fit_predict(self, customer_data):
        predictor = CLVPredictor()
        result = predictor.compute_historical_clv(customer_data)
        features = result[["tenure_months", "monthly_charges", "churn_probability"]]
        target = result["historical_clv"]
        predictor.fit(features, target, run_cv=False)
        predictions = predictor.predict(features)
        assert "predicted_clv" in predictions.columns
        assert "clv_tier" in predictions.columns
        assert len(predictions) == len(features)
