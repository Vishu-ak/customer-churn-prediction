"""
Tests for Monitoring & Alerting System
========================================
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.monitoring.alerts import (
    Alert,
    DataQualityMonitor,
    ModelHealthDashboard,
    PredictionMonitor,
)


class TestPredictionMonitor:

    def test_set_reference(self):
        monitor = PredictionMonitor()
        scores = np.random.default_rng(42).uniform(0, 1, 1000)
        monitor.set_reference(scores)
        assert monitor.reference_mean is not None
        assert monitor.reference_std is not None

    def test_no_alert_for_stable_predictions(self):
        monitor = PredictionMonitor(window_size=100)
        monitor.set_reference(np.full(1000, 0.3))
        for _ in range(100):
            alert = monitor.record(0.3 + np.random.normal(0, 0.01))
        assert alert is None

    def test_alert_on_drift(self):
        monitor = PredictionMonitor(window_size=100, mean_shift_threshold=0.05)
        monitor.set_reference(np.full(1000, 0.3))
        alerts = monitor.record_batch(np.full(100, 0.8))
        drift_alerts = [a for a in alerts if a.category == "prediction_drift"]
        assert len(drift_alerts) > 0

    def test_batch_recording(self):
        monitor = PredictionMonitor(window_size=200)
        monitor.set_reference(np.full(500, 0.2))
        alerts = monitor.record_batch(np.full(100, 0.2))
        assert isinstance(alerts, list)

    def test_get_stats(self):
        monitor = PredictionMonitor()
        for v in [0.1, 0.2, 0.3, 0.4, 0.5]:
            monitor.record(v)
        stats = monitor.get_stats()
        assert "mean" in stats
        assert "std" in stats
        assert "median" in stats


class TestDataQualityMonitor:

    def test_no_alerts_for_clean_data(self):
        monitor = DataQualityMonitor(
            expected_features=["a", "b"],
            numeric_ranges={"a": (0, 100)},
        )
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        alerts = monitor.validate(df)
        assert len(alerts) == 0

    def test_alerts_for_missing_features(self):
        monitor = DataQualityMonitor(expected_features=["a", "b", "c"])
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        alerts = monitor.validate(df)
        missing = [a for a in alerts if a.category == "data_quality" and "Missing" in a.title]
        assert len(missing) == 1

    def test_alerts_for_high_null_rate(self):
        monitor = DataQualityMonitor(max_null_rate=0.1)
        df = pd.DataFrame({"a": [1, None, None, None, None]})
        alerts = monitor.validate(df)
        null_alerts = [a for a in alerts if "Null" in a.title]
        assert len(null_alerts) > 0

    def test_quality_score(self):
        monitor = DataQualityMonitor()
        df = pd.DataFrame({"a": [1, 2, 3]})
        monitor.validate(df)
        score = monitor.get_quality_score()
        assert 0 <= score <= 1


class TestModelHealthDashboard:

    def test_initial_health_status(self):
        dashboard = ModelHealthDashboard()
        status = dashboard.get_health_status()
        assert status["status"] == "healthy"
        assert status["total_alerts"] == 0

    def test_record_prediction(self):
        dashboard = ModelHealthDashboard()
        alert = dashboard.record_prediction(0.5)
        assert alert is None or isinstance(alert, Alert)

    def test_validate_input(self):
        dashboard = ModelHealthDashboard()
        df = pd.DataFrame({"a": [1, 2, 3]})
        alerts = dashboard.validate_input(df)
        assert isinstance(alerts, list)
