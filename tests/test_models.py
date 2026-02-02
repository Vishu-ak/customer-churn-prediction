"""
Tests for Model Training and Inference
========================================
Tests covering:
  - XGBoost model fit and prediction
  - Random Forest model fit and prediction
  - Ensemble model fit and prediction
  - Probability output shapes and ranges
  - Model serialisation (save/load)
  - Metrics computation
  - Drift detector PSI computation
"""

import pickle
import tempfile
import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.xgboost_model import XGBoostChurnModel
from src.models.random_forest import RandomForestChurnModel
from src.models.ensemble import EnsembleModel
from src.evaluation.metrics import ChurnMetrics
from src.evaluation.drift_detector import DriftDetector, compute_psi


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def binary_dataset():
    """Synthetic classification dataset (1000 samples, 20 features)."""
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=12,
        n_redundant=4, class_sep=1.0, weights=[0.78, 0.22],
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_s = pd.Series(y, name="churned")
    split = 800
    return X_df[:split], X_df[split:], y_s[:split], y_s[split:]


@pytest.fixture(scope="module")
def trained_xgb(binary_dataset):
    X_tr, X_ts, y_tr, y_ts = binary_dataset
    model = XGBoostChurnModel(n_trials=0, cv_folds=2, random_state=42)
    model.fit(X_tr, y_tr)
    return model, X_ts, y_ts


@pytest.fixture(scope="module")
def trained_rf(binary_dataset):
    X_tr, X_ts, y_tr, y_ts = binary_dataset
    model = RandomForestChurnModel(n_estimators=50, random_state=42)
    model.fit(X_tr, y_tr, run_cv=False)
    return model, X_ts, y_ts


# ---------------------------------------------------------------------------
# XGBoost tests
# ---------------------------------------------------------------------------

class TestXGBoostModel:

    def test_fit_and_predict(self, trained_xgb):
        model, X_test, y_test = trained_xgb
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2), "predict_proba shape should be (n, 2)"

    def test_proba_sums_to_one(self, trained_xgb):
        model, X_test, _ = trained_xgb
        proba = model.predict_proba(X_test)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_proba_in_range(self, trained_xgb):
        model, X_test, _ = trained_xgb
        proba = model.predict_proba(X_test)[:, 1]
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_predict_binary_output(self, trained_xgb):
        model, X_test, _ = trained_xgb
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_feature_importances_set(self, trained_xgb):
        model, _, _ = trained_xgb
        assert model.feature_importances_ is not None
        assert len(model.feature_importances_) == 20

    def test_feature_importances_sum_to_one(self, trained_xgb):
        model, _, _ = trained_xgb
        np.testing.assert_allclose(
            model.feature_importances_.sum(), 1.0, atol=1e-4
        )

    def test_save_and_load(self, trained_xgb):
        model, X_test, _ = trained_xgb
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "xgb.pkl"
            model.save(path)
            loaded = XGBoostChurnModel.load(path)
            proba_orig = model.predict_proba(X_test)
            proba_loaded = loaded.predict_proba(X_test)
            np.testing.assert_allclose(proba_orig, proba_loaded, atol=1e-6)

    def test_raises_before_fit(self):
        model = XGBoostChurnModel()
        X = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(RuntimeError):
            model.predict_proba(X)


# ---------------------------------------------------------------------------
# Random Forest tests
# ---------------------------------------------------------------------------

class TestRandomForestModel:

    def test_fit_and_predict(self, trained_rf):
        model, X_test, _ = trained_rf
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2)

    def test_proba_in_range(self, trained_rf):
        model, X_test, _ = trained_rf
        proba = model.predict_proba(X_test)[:, 1]
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_feature_importance_df(self, trained_rf):
        model, _, _ = trained_rf
        df = model.get_feature_importance_df()
        assert "feature" in df.columns
        assert "importance" in df.columns
        assert len(df) == 20
        # Sorted descending
        assert df["importance"].is_monotonic_decreasing

    def test_save_and_load(self, trained_rf):
        model, X_test, _ = trained_rf
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rf.pkl"
            model.save(path)
            loaded = RandomForestChurnModel.load(path)
            proba_orig = model.predict_proba(X_test)
            proba_loaded = loaded.predict_proba(X_test)
            np.testing.assert_allclose(proba_orig, proba_loaded, atol=1e-6)


# ---------------------------------------------------------------------------
# Ensemble tests
# ---------------------------------------------------------------------------

class TestEnsembleModel:

    @pytest.fixture(scope="class")
    def trained_ensemble(self, binary_dataset):
        X_tr, X_ts, y_tr, y_ts = binary_dataset
        model = EnsembleModel(cv_folds=2, random_state=42)
        model.fit(X_tr.values, y_tr.values)
        return model, X_ts, y_ts

    def test_fit_and_predict(self, trained_ensemble):
        model, X_test, _ = trained_ensemble
        proba = model.predict_proba(X_test.values)
        assert proba.shape == (len(X_test), 2)

    def test_ensemble_proba_sums_to_one(self, trained_ensemble):
        model, X_test, _ = trained_ensemble
        proba = model.predict_proba(X_test.values)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_all_models_returns_dict(self, trained_ensemble):
        model, X_test, _ = trained_ensemble
        results = model.predict_all_models(X_test.values)
        assert set(results.keys()) == {"xgboost", "random_forest", "logistic_regression", "ensemble"}


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class TestChurnMetrics:

    @pytest.fixture(scope="class")
    def mock_preds(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 500)
        y_proba = np.clip(
            y_true * 0.7 + rng.normal(0, 0.2, 500), 0.01, 0.99
        )
        return y_true, y_proba

    def test_compute_all_returns_expected_keys(self, mock_preds, tmp_path):
        y_true, y_proba = mock_preds
        evaluator = ChurnMetrics(output_dir=tmp_path)
        metrics = evaluator.compute_all(y_true, y_proba)
        expected = {"roc_auc", "pr_auc", "f1", "precision", "recall", "brier_score", "log_loss"}
        assert expected.issubset(set(metrics.keys()))

    def test_roc_auc_above_random(self, mock_preds, tmp_path):
        y_true, y_proba = mock_preds
        evaluator = ChurnMetrics(output_dir=tmp_path)
        metrics = evaluator.compute_all(y_true, y_proba)
        assert metrics["roc_auc"] > 0.6, "AUC should be well above random"

    def test_metrics_in_valid_range(self, mock_preds, tmp_path):
        y_true, y_proba = mock_preds
        evaluator = ChurnMetrics(output_dir=tmp_path)
        metrics = evaluator.compute_all(y_true, y_proba)
        for key in ["roc_auc", "pr_auc", "f1", "precision", "recall"]:
            assert 0.0 <= metrics[key] <= 1.0, f"{key} out of [0,1]"

    def test_optimal_threshold_returns_valid_value(self, mock_preds, tmp_path):
        y_true, y_proba = mock_preds
        evaluator = ChurnMetrics(output_dir=tmp_path)
        thresh, score = evaluator.find_optimal_threshold(y_true, y_proba, metric="f1")
        assert 0.1 <= thresh <= 0.9
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Drift detector tests
# ---------------------------------------------------------------------------

class TestDriftDetector:

    def test_psi_stable_same_distribution(self):
        """PSI on identical distributions should be ~0."""
        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, 5000)
        psi = compute_psi(data, data)
        assert psi < 0.01, f"PSI should be near 0 for identical data, got {psi}"

    def test_psi_high_for_shifted_distribution(self):
        """PSI should be high for significantly shifted distributions."""
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 1, 5000)
        cur = rng.normal(5, 1, 5000)   # major shift
        psi = compute_psi(ref, cur)
        assert psi > 0.2, f"PSI should be >0.2 for shifted data, got {psi}"

    def test_drift_detector_fit_and_detect(self):
        rng = np.random.default_rng(1)
        n = 2000
        ref_df = pd.DataFrame({
            "monthly_charges": rng.normal(100, 30, n),
            "tenure_months": rng.exponential(24, n),
        })
        cur_df = pd.DataFrame({
            "monthly_charges": rng.normal(100, 30, n),
            "tenure_months": rng.exponential(24, n),
        })
        detector = DriftDetector()
        detector.fit(ref_df)
        result = detector.detect(cur_df)

        assert "feature_psi" in result
        assert "feature_ks" in result
        assert "status" in result
        assert result["status"] == "ok"

    def test_drift_detected_on_shifted_data(self):
        rng = np.random.default_rng(42)
        n = 2000
        ref_df = pd.DataFrame({
            "monthly_charges": rng.normal(100, 10, n),
        })
        cur_df = pd.DataFrame({
            "monthly_charges": rng.normal(200, 10, n),   # obvious shift
        })
        detector = DriftDetector()
        detector.fit(ref_df)
        result = detector.detect(cur_df)
        assert result["status"] in ("warning", "critical")

    def test_psi_summary_dataframe(self):
        rng = np.random.default_rng(5)
        n = 1000
        ref_df = pd.DataFrame({"a": rng.normal(0, 1, n)})
        cur_df = pd.DataFrame({"a": rng.normal(3, 1, n)})
        detector = DriftDetector()
        detector.fit(ref_df)
        result = detector.detect(cur_df)
        summary = detector.get_psi_summary(result)
        assert isinstance(summary, pd.DataFrame)
        assert "feature" in summary.columns
        assert "psi" in summary.columns
        assert "severity" in summary.columns
