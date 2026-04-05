"""
Tests for Customer Segmentation Module
=========================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.segmentation.customer_segments import CustomerSegmenter


@pytest.fixture(scope="module")
def sample_data():
    rng = np.random.default_rng(42)
    n = 500
    return pd.DataFrame({
        "tenure_months": rng.uniform(1, 60, n),
        "monthly_charges": rng.uniform(50, 500, n),
        "login_frequency_30d": rng.uniform(0, 50, n),
        "feature_adoption_rate": rng.uniform(0, 1, n),
        "support_tickets_last_3m": rng.integers(0, 10, n),
        "days_since_last_login": rng.uniform(0, 90, n),
        "nps_score": rng.uniform(1, 10, n),
        "engagement_score": rng.uniform(0, 1, n),
        "rfm_composite_score": rng.uniform(1, 5, n),
        "seats_utilization_rate": rng.uniform(0, 1, n),
        "churned": rng.integers(0, 2, n),
    })


class TestCustomerSegmenter:

    def test_fit_returns_self(self, sample_data):
        seg = CustomerSegmenter(n_clusters=3)
        result = seg.fit(sample_data)
        assert result is seg

    def test_cluster_count(self, sample_data):
        seg = CustomerSegmenter(n_clusters=4)
        seg.fit(sample_data)
        profiles = seg.get_segment_summary()
        assert len(profiles) == 4

    def test_silhouette_score_computed(self, sample_data):
        seg = CustomerSegmenter(n_clusters=3)
        seg.fit(sample_data)
        assert "silhouette_score" in seg.metrics_
        assert -1 <= seg.metrics_["silhouette_score"] <= 1

    def test_segment_labels_assigned(self, sample_data):
        seg = CustomerSegmenter(n_clusters=3)
        seg.fit(sample_data)
        assert len(seg.segment_labels_) == 3
        for label in seg.segment_labels_.values():
            assert isinstance(label, str)
            assert len(label) > 0

    def test_predict_returns_array(self, sample_data):
        seg = CustomerSegmenter(n_clusters=3, method="kmeans")
        seg.fit(sample_data)
        labels = seg.predict(sample_data)
        assert len(labels) == len(sample_data)

    def test_find_optimal_k(self, sample_data):
        seg = CustomerSegmenter()
        results = seg.find_optimal_k(sample_data, k_range=(2, 5))
        assert len(results) == 4
        for k, sil in results.items():
            assert 2 <= k <= 5
            assert -1 <= sil <= 1

    def test_minibatch_kmeans(self, sample_data):
        seg = CustomerSegmenter(n_clusters=3, method="minibatch_kmeans")
        seg.fit(sample_data)
        profiles = seg.get_segment_summary()
        assert len(profiles) == 3

    def test_raises_on_insufficient_features(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        seg = CustomerSegmenter(n_clusters=2)
        with pytest.raises(ValueError, match="at least 3"):
            seg.fit(df)
