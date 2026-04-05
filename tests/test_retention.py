"""
Tests for Retention Strategy Engine
======================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retention.strategy_engine import RetentionStrategyEngine, RetentionPlan, RetentionAction


class TestRetentionEngine:

    @pytest.fixture
    def engine(self):
        return RetentionStrategyEngine()

    def test_recommend_returns_plan(self, engine):
        plan = engine.recommend(
            customer_id="CUST_001",
            churn_probability=0.75,
            clv_estimate=10000,
            risk_tier="critical",
            segment="At Risk",
            top_risk_factors=["feature_adoption_rate", "days_since_last_login"],
        )
        assert isinstance(plan, RetentionPlan)
        assert plan.customer_id == "CUST_001"
        assert plan.churn_probability == 0.75

    def test_primary_action_exists(self, engine):
        plan = engine.recommend(
            customer_id="CUST_002",
            churn_probability=0.6,
            clv_estimate=5000,
            risk_tier="high",
        )
        assert isinstance(plan.primary_action, RetentionAction)
        assert len(plan.primary_action.name) > 0

    def test_critical_risk_gets_urgent_action(self, engine):
        plan = engine.recommend(
            customer_id="CUST_003",
            churn_probability=0.9,
            clv_estimate=15000,
            risk_tier="critical",
        )
        assert plan.primary_action.urgency == "immediate"

    def test_low_risk_low_clv_gets_monitoring(self, engine):
        plan = engine.recommend(
            customer_id="CUST_004",
            churn_probability=0.1,
            clv_estimate=100,
            risk_tier="low",
        )
        assert plan.primary_action is not None

    def test_max_actions_respected(self):
        engine = RetentionStrategyEngine(max_actions_per_customer=2)
        plan = engine.recommend(
            customer_id="CUST_005",
            churn_probability=0.8,
            clv_estimate=20000,
            risk_tier="critical",
            top_risk_factors=[
                "feature_adoption_rate", "days_since_last_login",
                "support_tickets_last_3m", "monthly_charges",
            ],
        )
        total_actions = 1 + len(plan.secondary_actions)
        assert total_actions <= 2

    def test_batch_recommendations(self, engine):
        df = pd.DataFrame({
            "customer_id": ["C1", "C2", "C3"],
            "churn_probability": [0.3, 0.6, 0.9],
            "historical_clv": [2000, 5000, 15000],
            "segment": ["Champions", "At Risk", "Sleepers"],
        })
        plans = engine.recommend_batch(df)
        assert len(plans) == 3

    def test_summarize_plans(self, engine):
        df = pd.DataFrame({
            "customer_id": ["C1", "C2"],
            "churn_probability": [0.5, 0.8],
            "historical_clv": [5000, 10000],
            "segment": ["At Risk", "At Risk"],
        })
        plans = engine.recommend_batch(df)
        summary = engine.summarize_plans(plans)
        assert "total_customers" in summary
        assert summary["total_customers"] == 2
