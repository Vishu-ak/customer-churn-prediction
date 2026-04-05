"""
Tests for Campaign Optimization Engine
=========================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.campaign.optimizer import CampaignOptimizer, CampaignPlan


@pytest.fixture
def customer_data():
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(n)],
        "churn_probability": rng.uniform(0, 1, n),
        "historical_clv": rng.uniform(500, 20000, n),
    })


class TestCampaignOptimizer:

    def test_optimize_returns_plan(self, customer_data):
        optimizer = CampaignOptimizer(total_budget=10000)
        plan = optimizer.optimize(customer_data)
        assert isinstance(plan, CampaignPlan)

    def test_budget_respected(self, customer_data):
        budget = 5000.0
        optimizer = CampaignOptimizer(total_budget=budget)
        plan = optimizer.optimize(customer_data)
        assert plan.allocated_budget <= budget
        assert plan.remaining_budget >= 0

    def test_targets_have_required_fields(self, customer_data):
        optimizer = CampaignOptimizer(total_budget=20000)
        plan = optimizer.optimize(customer_data)
        for target in plan.targets:
            assert target.customer_id
            assert target.intervention
            assert target.intervention_cost > 0
            assert target.priority_rank > 0

    def test_targets_sorted_by_priority(self, customer_data):
        optimizer = CampaignOptimizer(total_budget=20000)
        plan = optimizer.optimize(customer_data)
        if len(plan.targets) > 1:
            ranks = [t.priority_rank for t in plan.targets]
            assert ranks == sorted(ranks)

    def test_min_churn_probability_filter(self, customer_data):
        optimizer = CampaignOptimizer(
            total_budget=50000,
            min_churn_probability=0.5,
        )
        plan = optimizer.optimize(customer_data)
        for target in plan.targets:
            assert target.churn_probability >= 0.5

    def test_empty_plan_for_no_eligible(self):
        df = pd.DataFrame({
            "customer_id": ["C1", "C2"],
            "churn_probability": [0.01, 0.02],
            "historical_clv": [100, 200],
        })
        optimizer = CampaignOptimizer(min_churn_probability=0.5)
        plan = optimizer.optimize(df)
        assert len(plan.targets) == 0

    def test_summary_contains_metrics(self, customer_data):
        optimizer = CampaignOptimizer(total_budget=15000)
        plan = optimizer.optimize(customer_data)
        summary = plan.summary
        if plan.targets:
            assert "total_targets" in summary
            assert "projected_revenue_saved" in summary
            assert "projected_roi" in summary

    def test_custom_intervention_costs(self, customer_data):
        custom_costs = {"email": 1.0, "call": 10.0}
        custom_rates = {"email": 0.05, "call": 0.20}
        optimizer = CampaignOptimizer(
            total_budget=5000,
            intervention_costs=custom_costs,
            intervention_success_rates=custom_rates,
        )
        plan = optimizer.optimize(customer_data)
        if plan.targets:
            for t in plan.targets:
                assert t.intervention in custom_costs
