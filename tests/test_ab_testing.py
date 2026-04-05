"""
Tests for A/B Testing Framework
=================================
"""

import numpy as np
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experimentation.ab_testing import ABTestFramework, ExperimentResult


class TestABTestFramework:

    @pytest.fixture
    def framework(self):
        return ABTestFramework(confidence_level=0.95, min_sample_size=30)

    def test_create_experiment(self, framework):
        framework.create_experiment("test_1", "Control", "Treatment")
        assert "test_1" in framework.experiments

    def test_record_and_analyze_proportions(self, framework):
        framework.create_experiment("test_prop")
        framework.record_batch(
            "test_prop",
            control_conversions=80,
            control_total=1000,
            treatment_conversions=120,
            treatment_total=1000,
        )
        result = framework.analyze_proportions("test_prop")
        assert isinstance(result, ExperimentResult)
        assert 0 <= result.p_value <= 1
        assert result.sample_size == 2000

    def test_significant_result_detection(self, framework):
        framework.create_experiment("test_sig")
        framework.record_batch("test_sig", 50, 1000, 150, 1000)
        result = framework.analyze_proportions("test_sig")
        assert result.is_significant is True
        assert result.winner is not None

    def test_non_significant_result(self, framework):
        framework.create_experiment("test_nosig")
        framework.record_batch("test_nosig", 100, 1000, 102, 1000)
        result = framework.analyze_proportions("test_nosig")
        assert result.is_significant is False

    def test_analyze_continuous(self, framework):
        framework.create_experiment("test_cont")
        rng = np.random.default_rng(42)
        for _ in range(200):
            framework.record_observation("test_cont", "control", False, rng.normal(0.7, 0.1))
            framework.record_observation("test_cont", "treatment", False, rng.normal(0.8, 0.1))
        result = framework.analyze_continuous("test_cont")
        assert result.method == "welch_t_test"
        assert "control_mean" in result.details

    def test_required_sample_size(self):
        n = ABTestFramework.required_sample_size(
            baseline_rate=0.22,
            minimum_detectable_effect=0.10,
        )
        assert n > 0
        assert isinstance(n, int)

    def test_bayesian_probability(self, framework):
        framework.create_experiment("test_bayes")
        framework.record_batch("test_bayes", 100, 1000, 150, 1000)
        result = framework.analyze_proportions("test_bayes")
        assert result.bayesian_prob_b_better is not None
        assert 0 <= result.bayesian_prob_b_better <= 1

    def test_model_comparison(self, framework):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 500)
        model_a = np.clip(y_true * 0.6 + rng.normal(0, 0.2, 500), 0.01, 0.99)
        model_b = np.clip(y_true * 0.8 + rng.normal(0, 0.15, 500), 0.01, 0.99)
        result = framework.compare_models("model_cmp", y_true, model_a, model_b)
        assert result.method == "mcnemar_test"
        assert "auc_model_a" in result.details
        assert "auc_model_b" in result.details
