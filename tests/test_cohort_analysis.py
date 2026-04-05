"""
Tests for Cohort Analysis Module
===================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.cohort_analysis import CohortAnalyzer


@pytest.fixture(scope="module")
def customer_data():
    rng = np.random.default_rng(42)
    n = 500
    return pd.DataFrame({
        "tenure_months": rng.uniform(1, 60, n),
        "monthly_charges": rng.uniform(50, 500, n),
        "login_frequency_30d": rng.uniform(0, 50, n),
        "feature_adoption_rate": rng.uniform(0, 1, n),
        "support_tickets_last_3m": rng.integers(0, 10, n),
        "nps_score": rng.uniform(1, 10, n),
        "days_since_last_login": rng.uniform(0, 90, n),
        "plan_tier": rng.choice(["Starter", "Growth", "Professional", "Enterprise"], n),
        "contract_type": rng.choice(["Month-to-Month", "One Year", "Two Year"], n),
        "churned": rng.integers(0, 2, n),
    })


class TestCohortAnalyzer:

    def test_analyze_returns_results(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        assert "cohort_stats" in result
        assert "comparisons" in result
        assert "insights" in result

    def test_cohort_stats_structure(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        stats = result["cohort_stats"]
        assert isinstance(stats, pd.DataFrame)
        assert "cohort" in stats.columns
        assert "churn_rate" in stats.columns
        assert "size" in stats.columns
        assert len(stats) == 4  # 4 plan tiers

    def test_churn_rates_in_range(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        for _, row in result["cohort_stats"].iterrows():
            assert 0 <= row["churn_rate"] <= 1

    def test_pairwise_comparisons(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        comparisons = result["comparisons"]
        assert len(comparisons) == 6  # C(4,2) = 6

    def test_p_values_valid(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        for comp in result["comparisons"]:
            assert 0 <= comp["p_value"] <= 1

    def test_insights_generated(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        assert len(result["insights"]) > 0

    def test_retention_curves(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        curves = result["retention_curves"]
        assert len(curves) == 4
        for cohort, rates in curves.items():
            assert len(rates) > 0
            for r in rates:
                assert 0 <= r <= 1

    def test_tenure_cohort_analysis(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze_by_tenure_cohort(customer_data)
        assert "cohort_stats" in result

    def test_contract_type_cohorts(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="contract_type")
        result = analyzer.analyze(customer_data)
        assert len(result["cohort_stats"]) == 3

    def test_raises_on_missing_column(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="nonexistent")
        with pytest.raises(ValueError):
            analyzer.analyze(customer_data)

    def test_feature_comparison(self, customer_data):
        analyzer = CohortAnalyzer(cohort_column="plan_tier")
        result = analyzer.analyze(customer_data)
        fc = result["feature_comparison"]
        assert isinstance(fc, pd.DataFrame)
        assert "cohort" in fc.columns
        assert "feature" in fc.columns
        assert "mean" in fc.columns
