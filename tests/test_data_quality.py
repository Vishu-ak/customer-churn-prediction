"""
Tests for Data Quality Framework
===================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.quality import DataQualityFramework, QualityReport


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "tenure_months": rng.uniform(0, 60, n),
        "monthly_charges": rng.uniform(50, 500, n),
        "total_charges": rng.uniform(100, 30000, n),
        "feature_adoption_rate": rng.uniform(0, 1, n),
        "login_frequency_30d": rng.uniform(0, 50, n),
        "login_frequency_90d": rng.uniform(0, 150, n),
        "support_tickets_last_3m": rng.integers(0, 10, n),
        "nps_score": rng.uniform(0, 10, n),
        "days_since_last_login": rng.uniform(0, 90, n),
        "active_users_count": rng.integers(1, 20, n),
        "seats_used": rng.integers(1, 10, n),
        "seats_total": rng.integers(10, 20, n),
        "contract_type": rng.choice(["Month-to-Month", "One Year", "Two Year"], n),
        "plan_tier": rng.choice(["Starter", "Growth", "Professional", "Enterprise"], n),
        "churned": rng.integers(0, 2, n),
    })


class TestDataQualityFramework:

    def test_validate_returns_report(self, sample_data):
        framework = DataQualityFramework()
        report = framework.validate(sample_data)
        assert isinstance(report, QualityReport)
        assert report.row_count == len(sample_data)
        assert report.column_count == len(sample_data.columns)

    def test_overall_score_in_range(self, sample_data):
        framework = DataQualityFramework()
        report = framework.validate(sample_data)
        assert 0 <= report.overall_score <= 1

    def test_profiles_generated(self, sample_data):
        framework = DataQualityFramework()
        report = framework.validate(sample_data)
        assert len(report.profiles) == len(sample_data.columns)

    def test_detects_null_issues(self):
        df = pd.DataFrame({
            "tenure_months": [1, None, None, None, 5],
            "monthly_charges": [100, 200, 300, 400, 500],
        })
        framework = DataQualityFramework(max_null_rate=0.05)
        report = framework.validate(df)
        null_issues = [i for i in report.issues if i.issue_type == "high_null_rate"]
        assert len(null_issues) > 0

    def test_detects_range_violations(self):
        df = pd.DataFrame({
            "tenure_months": [-5, 200, 10, 20, 30],
            "monthly_charges": [100, 200, 300, 400, 500],
        })
        framework = DataQualityFramework()
        report = framework.validate(df)
        range_issues = [i for i in report.issues if "minimum" in i.issue_type or "maximum" in i.issue_type]
        assert len(range_issues) > 0

    def test_detects_business_rule_violations(self):
        df = pd.DataFrame({
            "seats_used": [15, 5, 3],
            "seats_total": [10, 10, 10],
        })
        framework = DataQualityFramework()
        report = framework.validate(df)
        biz_issues = [i for i in report.issues if i.issue_type == "business_rule_violation"]
        assert len(biz_issues) > 0

    def test_detects_duplicates(self):
        df = pd.DataFrame({
            "a": [1, 1, 2, 3],
            "b": [4, 4, 5, 6],
        })
        framework = DataQualityFramework()
        report = framework.validate(df)
        dup_issues = [i for i in report.issues if i.issue_type == "duplicate_rows"]
        assert len(dup_issues) > 0

    def test_summary_counts(self, sample_data):
        framework = DataQualityFramework()
        report = framework.validate(sample_data)
        assert "total_issues" in report.summary
        assert "error_count" in report.summary
        assert "warning_count" in report.summary
