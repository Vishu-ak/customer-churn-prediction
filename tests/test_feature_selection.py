"""
Tests for Advanced Feature Selection
=======================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.feature_selection import FeatureSelector


@pytest.fixture(scope="module")
def classification_data():
    rng = np.random.default_rng(42)
    n = 500
    n_features = 20
    X = pd.DataFrame(
        rng.normal(0, 1, (n, n_features)),
        columns=[f"feature_{i}" for i in range(n_features)],
    )
    y = pd.Series((X["feature_0"] + X["feature_1"] + rng.normal(0, 0.5, n) > 0).astype(int))
    return X, y


class TestFeatureSelector:

    def test_fit_returns_self(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=10)
        result = selector.fit(X, y, methods=["mutual_information", "variance"])
        assert result is selector

    def test_selected_features_count(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=8)
        selector.fit(X, y, methods=["mutual_information", "variance"])
        assert len(selector.selected_features_) == 8

    def test_transform_reduces_columns(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=5)
        selector.fit(X, y, methods=["mutual_information", "variance"])
        X_reduced = selector.transform(X)
        assert X_reduced.shape[1] == 5
        assert X_reduced.shape[0] == len(X)

    def test_fit_transform(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=7)
        X_reduced = selector.fit_transform(X, y)
        assert X_reduced.shape[1] == 7

    def test_feature_ranking(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=10)
        selector.fit(X, y, methods=["mutual_information", "variance"])
        ranking = selector.get_feature_ranking()
        assert "feature" in ranking.columns
        assert "aggregate_score" in ranking.columns
        assert len(ranking) == 20

    def test_raises_before_fit(self):
        selector = FeatureSelector()
        X = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(RuntimeError):
            selector.transform(X)

    def test_rfe_method(self, classification_data):
        X, y = classification_data
        selector = FeatureSelector(n_features_to_select=5)
        selector.fit(X, y, methods=["rfe"])
        assert len(selector.selected_features_) == 5
