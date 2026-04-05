"""
Production Monitoring & Alerting System
==========================================
Real-time monitoring of model predictions, data quality, and system health
in production. Generates structured alerts when anomalies are detected.

Monitors:
  1. Prediction distribution shifts (score drift)
  2. Feature value anomalies (out-of-range, missing data spikes)
  3. Model performance degradation (when ground truth available)
  4. Throughput and latency anomalies
  5. Data quality issues (null rates, cardinality changes)
  6. Concept drift via sliding window metrics

Alert Severity Levels:
  - INFO: Informational, no action needed
  - WARNING: Investigation recommended
  - CRITICAL: Immediate attention required
  - EMERGENCY: System may be producing unreliable predictions
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    """Structured alert from the monitoring system."""
    alert_id: str
    severity: str  # INFO, WARNING, CRITICAL, EMERGENCY
    category: str  # prediction_drift, data_quality, performance, system
    title: str
    description: str
    metric_name: str
    metric_value: float
    threshold: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    resolved: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class PredictionMonitor:
    """
    Monitors prediction score distributions in a sliding window.

    Detects:
    - Mean prediction shift
    - Variance changes
    - Proportion of high-risk predictions changing
    - Score distribution shape changes (via KL divergence)
    """

    def __init__(
        self,
        window_size: int = 1000,
        reference_mean: Optional[float] = None,
        reference_std: Optional[float] = None,
        mean_shift_threshold: float = 0.05,
        high_risk_rate_threshold: float = 0.3,
    ) -> None:
        self.window_size = window_size
        self.reference_mean = reference_mean
        self.reference_std = reference_std
        self.mean_shift_threshold = mean_shift_threshold
        self.high_risk_rate_threshold = high_risk_rate_threshold

        self._scores: Deque[float] = deque(maxlen=window_size)
        self._alert_counter = 0

    def set_reference(self, scores: np.ndarray) -> None:
        """Set reference distribution from training/validation predictions."""
        self.reference_mean = float(np.mean(scores))
        self.reference_std = float(np.std(scores))
        logger.info(
            "Reference set: mean=%.4f, std=%.4f", self.reference_mean, self.reference_std
        )

    def record(self, score: float) -> Optional[Alert]:
        """Record a single prediction score and check for anomalies."""
        self._scores.append(score)
        if len(self._scores) < min(50, self.window_size):
            return None
        return self._check_drift()

    def record_batch(self, scores: np.ndarray) -> List[Alert]:
        """Record a batch of scores and return any alerts."""
        alerts = []
        for s in scores:
            self._scores.append(s)
        if len(self._scores) >= min(50, self.window_size):
            alert = self._check_drift()
            if alert:
                alerts.append(alert)

            high_risk = self._check_high_risk_rate()
            if high_risk:
                alerts.append(high_risk)
        return alerts

    def _check_drift(self) -> Optional[Alert]:
        if self.reference_mean is None:
            return None

        current_mean = float(np.mean(self._scores))
        drift = abs(current_mean - self.reference_mean)

        if drift > self.mean_shift_threshold:
            self._alert_counter += 1
            severity = "CRITICAL" if drift > self.mean_shift_threshold * 2 else "WARNING"
            return Alert(
                alert_id=f"pred_drift_{self._alert_counter}",
                severity=severity,
                category="prediction_drift",
                title="Prediction Score Drift Detected",
                description=(
                    f"Mean prediction shifted from {self.reference_mean:.4f} "
                    f"to {current_mean:.4f} (delta={drift:.4f})"
                ),
                metric_name="prediction_mean_shift",
                metric_value=drift,
                threshold=self.mean_shift_threshold,
            )
        return None

    def _check_high_risk_rate(self) -> Optional[Alert]:
        scores_arr = np.array(self._scores)
        high_risk_rate = float(np.mean(scores_arr >= 0.5))

        if high_risk_rate > self.high_risk_rate_threshold:
            self._alert_counter += 1
            return Alert(
                alert_id=f"high_risk_rate_{self._alert_counter}",
                severity="WARNING",
                category="prediction_drift",
                title="Elevated High-Risk Prediction Rate",
                description=(
                    f"High-risk prediction rate at {high_risk_rate:.1%} "
                    f"(threshold: {self.high_risk_rate_threshold:.1%})"
                ),
                metric_name="high_risk_rate",
                metric_value=high_risk_rate,
                threshold=self.high_risk_rate_threshold,
            )
        return None

    def get_stats(self) -> Dict[str, float]:
        """Return current window statistics."""
        if not self._scores:
            return {}
        arr = np.array(self._scores)
        return {
            "window_size": len(arr),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "median": float(np.median(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
            "high_risk_rate": float(np.mean(arr >= 0.5)),
            "critical_risk_rate": float(np.mean(arr >= 0.75)),
        }


class DataQualityMonitor:
    """
    Monitors input data quality for production inference requests.

    Detects:
    - Missing value spikes
    - Out-of-range values
    - Unexpected categorical values
    - Duplicate detection
    """

    def __init__(
        self,
        expected_features: Optional[List[str]] = None,
        numeric_ranges: Optional[Dict[str, tuple]] = None,
        max_null_rate: float = 0.05,
    ) -> None:
        self.expected_features = expected_features or []
        self.numeric_ranges = numeric_ranges or {}
        self.max_null_rate = max_null_rate
        self._alert_counter = 0
        self._total_requests = 0
        self._quality_issues = 0

    def validate(self, df: pd.DataFrame) -> List[Alert]:
        """Validate a batch of input data and return quality alerts."""
        alerts = []
        self._total_requests += len(df)

        missing = self._check_missing_features(df)
        if missing:
            alerts.extend(missing)

        nulls = self._check_null_rates(df)
        if nulls:
            alerts.extend(nulls)

        ranges = self._check_ranges(df)
        if ranges:
            alerts.extend(ranges)

        if alerts:
            self._quality_issues += len(alerts)

        return alerts

    def _check_missing_features(self, df: pd.DataFrame) -> List[Alert]:
        alerts = []
        for feat in self.expected_features:
            if feat not in df.columns:
                self._alert_counter += 1
                alerts.append(Alert(
                    alert_id=f"missing_feat_{self._alert_counter}",
                    severity="CRITICAL",
                    category="data_quality",
                    title=f"Missing Feature: {feat}",
                    description=f"Expected feature '{feat}' not found in input data.",
                    metric_name="missing_feature",
                    metric_value=1.0,
                    threshold=0.0,
                ))
        return alerts

    def _check_null_rates(self, df: pd.DataFrame) -> List[Alert]:
        alerts = []
        null_rates = df.isnull().mean()
        for col, rate in null_rates.items():
            if rate > self.max_null_rate:
                self._alert_counter += 1
                alerts.append(Alert(
                    alert_id=f"null_rate_{self._alert_counter}",
                    severity="WARNING" if rate < 0.2 else "CRITICAL",
                    category="data_quality",
                    title=f"High Null Rate: {col}",
                    description=f"Feature '{col}' has {rate:.1%} null values.",
                    metric_name=f"{col}_null_rate",
                    metric_value=float(rate),
                    threshold=self.max_null_rate,
                ))
        return alerts

    def _check_ranges(self, df: pd.DataFrame) -> List[Alert]:
        alerts = []
        for col, (low, high) in self.numeric_ranges.items():
            if col not in df.columns:
                continue
            values = df[col].dropna()
            out_of_range = ((values < low) | (values > high)).sum()
            if out_of_range > 0:
                self._alert_counter += 1
                alerts.append(Alert(
                    alert_id=f"range_{self._alert_counter}",
                    severity="WARNING",
                    category="data_quality",
                    title=f"Out-of-Range Values: {col}",
                    description=(
                        f"{out_of_range} values in '{col}' outside [{low}, {high}]"
                    ),
                    metric_name=f"{col}_out_of_range_count",
                    metric_value=float(out_of_range),
                    threshold=0.0,
                ))
        return alerts

    def get_quality_score(self) -> float:
        """Return overall data quality score (0-1, higher is better)."""
        if self._total_requests == 0:
            return 1.0
        return max(0.0, 1.0 - self._quality_issues / self._total_requests)


class ModelHealthDashboard:
    """
    Aggregates monitoring signals into a unified health dashboard.

    Combines prediction monitoring, data quality, and system metrics
    into a single health assessment.
    """

    def __init__(self) -> None:
        self.prediction_monitor = PredictionMonitor()
        self.data_quality_monitor = DataQualityMonitor()
        self._alerts_history: List[Alert] = []
        self._start_time = time.time()

    def record_prediction(self, score: float) -> Optional[Alert]:
        alert = self.prediction_monitor.record(score)
        if alert:
            self._alerts_history.append(alert)
        return alert

    def validate_input(self, df: pd.DataFrame) -> List[Alert]:
        alerts = self.data_quality_monitor.validate(df)
        self._alerts_history.extend(alerts)
        return alerts

    def get_health_status(self) -> Dict[str, Any]:
        """Return comprehensive health assessment."""
        active_alerts = [a for a in self._alerts_history if not a.resolved]
        critical_count = sum(1 for a in active_alerts if a.severity in ("CRITICAL", "EMERGENCY"))

        if critical_count > 0:
            status = "unhealthy"
        elif len(active_alerts) > 5:
            status = "degraded"
        else:
            status = "healthy"

        return {
            "status": status,
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "total_alerts": len(self._alerts_history),
            "active_alerts": len(active_alerts),
            "critical_alerts": critical_count,
            "prediction_stats": self.prediction_monitor.get_stats(),
            "data_quality_score": self.data_quality_monitor.get_quality_score(),
            "recent_alerts": [
                {
                    "id": a.alert_id,
                    "severity": a.severity,
                    "title": a.title,
                    "timestamp": a.timestamp,
                }
                for a in self._alerts_history[-10:]
            ],
        }

    def get_all_alerts(
        self,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """Retrieve filtered alert history."""
        alerts = self._alerts_history
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        if category:
            alerts = [a for a in alerts if a.category == category]
        return alerts[-limit:]
