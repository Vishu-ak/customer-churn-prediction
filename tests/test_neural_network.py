"""
Tests for Neural Network Model
=================================
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import sys
from pathlib import Path
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.neural_network import NeuralNetworkChurnModel


@pytest.fixture(scope="module")
def binary_dataset():
    X, y = make_classification(
        n_samples=500, n_features=15, n_informative=8,
        n_redundant=3, random_state=42, weights=[0.78, 0.22],
    )
    X_df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(X.shape[1])])
    y_s = pd.Series(y)
    return X_df[:400], X_df[400:], y_s[:400], y_s[400:]


class TestNeuralNetworkModel:

    def test_fit_and_predict(self, binary_dataset):
        X_tr, X_ts, y_tr, _ = binary_dataset
        model = NeuralNetworkChurnModel(hidden_layers=(32, 16), max_iter=50)
        model.fit(X_tr, y_tr, run_cv=False)
        proba = model.predict_proba(X_ts)
        assert proba.shape == (len(X_ts), 2)

    def test_proba_in_range(self, binary_dataset):
        X_tr, X_ts, y_tr, _ = binary_dataset
        model = NeuralNetworkChurnModel(hidden_layers=(32, 16), max_iter=50)
        model.fit(X_tr, y_tr, run_cv=False)
        proba = model.predict_proba(X_ts)[:, 1]
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_predict_binary(self, binary_dataset):
        X_tr, X_ts, y_tr, _ = binary_dataset
        model = NeuralNetworkChurnModel(hidden_layers=(32, 16), max_iter=50)
        model.fit(X_tr, y_tr, run_cv=False)
        preds = model.predict(X_ts)
        assert set(preds).issubset({0, 1})

    def test_cv_scores_computed(self, binary_dataset):
        X_tr, _, y_tr, _ = binary_dataset
        model = NeuralNetworkChurnModel(hidden_layers=(16,), max_iter=30, cv_folds=3)
        model.fit(X_tr, y_tr, run_cv=True)
        assert len(model.cv_auc_scores_) == 3
        for score in model.cv_auc_scores_:
            assert 0 <= score <= 1

    def test_save_and_load(self, binary_dataset):
        X_tr, X_ts, y_tr, _ = binary_dataset
        model = NeuralNetworkChurnModel(hidden_layers=(16,), max_iter=30)
        model.fit(X_tr, y_tr, run_cv=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nn.pkl"
            model.save(path)
            loaded = NeuralNetworkChurnModel.load(path)
            proba_orig = model.predict_proba(X_ts)
            proba_loaded = loaded.predict_proba(X_ts)
            np.testing.assert_allclose(proba_orig, proba_loaded, atol=1e-6)

    def test_raises_before_fit(self):
        model = NeuralNetworkChurnModel()
        X = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(RuntimeError):
            model.predict_proba(X)
