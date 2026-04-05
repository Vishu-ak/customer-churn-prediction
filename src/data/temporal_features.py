"""
Time Series Feature Engineering
==================================
Constructs temporal features that capture customer behavior trends
over multiple time windows.

Temporal features are critical for early churn detection because
behavioral changes (declining engagement, increasing support load)
often precede churn by weeks or months.

Feature categories:
  1. Trend features — direction of change (increasing/decreasing)
  2. Velocity features — rate of change
  3. Acceleration features — change in rate of change
  4. Seasonality features — periodic patterns
  5. Lag features — past values at specific offsets
  6. Rolling statistics — moving averages, min, max, variance
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TemporalFeatureEngineer:
    """
    Constructs time-aware features from customer behavioral data.

    Designed to work with snapshot data (point-in-time features) by
    computing trend proxies from available multi-window metrics
    (e.g., 30-day vs 90-day login frequencies).

    Parameters
    ----------
    windows : list of int
        Time windows in days for rolling computations.
    """

    def __init__(self, windows: Optional[List[int]] = None) -> None:
        self.windows = windows or [7, 14, 30, 60, 90]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all temporal features."""
        df = df.copy()
        df = self._engagement_velocity(df)
        df = self._support_acceleration(df)
        df = self._login_momentum(df)
        df = self._tenure_lifecycle_stage(df)
        df = self._contract_urgency(df)
        df = self._payment_trend(df)
        df = self._recency_decay(df)
        df = self._activity_consistency(df)

        logger.info("Temporal features computed: %d new columns", self._count_new(df))
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply temporal features to new data (same logic as fit_transform)."""
        return self.fit_transform(df)

    def _engagement_velocity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rate of change in engagement signals."""
        if "login_frequency_30d" in df.columns and "login_frequency_90d" in df.columns:
            monthly_rate_90 = df["login_frequency_90d"] / 3.0
            df["engagement_velocity"] = (
                (df["login_frequency_30d"] - monthly_rate_90)
                / monthly_rate_90.clip(lower=1)
            ).clip(-3, 3)

            df["engagement_acceleration"] = np.where(
                monthly_rate_90 > 0,
                (df["login_frequency_30d"] - 2 * monthly_rate_90) / monthly_rate_90.clip(lower=1),
                0.0,
            )

            df["is_engagement_declining"] = (df["engagement_velocity"] < -0.2).astype(int)
            df["is_engagement_surging"] = (df["engagement_velocity"] > 0.5).astype(int)

        return df

    def _support_acceleration(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trend in support ticket volume."""
        if "support_tickets_last_3m" in df.columns and "support_tickets_total" in df.columns:
            monthly_rate = df["support_tickets_last_3m"] / 3.0
            if "tenure_months" in df.columns:
                historical_rate = (
                    df["support_tickets_total"] / df["tenure_months"].clip(lower=1)
                )
                df["support_velocity"] = (
                    (monthly_rate - historical_rate) / historical_rate.clip(lower=0.1)
                ).clip(-3, 3)
            else:
                df["support_velocity"] = 0.0

            df["support_intensity"] = (
                df["support_tickets_last_3m"] / df["support_tickets_total"].clip(lower=1)
            ).clip(0, 1)

            df["is_support_escalating"] = (df["support_tickets_last_3m"] >= 3).astype(int)

        return df

    def _login_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """Login frequency momentum features."""
        if "login_frequency_30d" in df.columns and "days_since_last_login" in df.columns:
            expected_gap = np.where(
                df["login_frequency_30d"] > 0,
                30.0 / df["login_frequency_30d"],
                90.0,
            )
            df["login_gap_ratio"] = (
                df["days_since_last_login"] / np.maximum(expected_gap, 1)
            ).clip(0, 10)

            df["is_overdue_login"] = (df["login_gap_ratio"] > 2.0).astype(int)

            df["login_recency_score"] = np.exp(
                -df["days_since_last_login"] / 30.0
            ).clip(0, 1)

        return df

    def _tenure_lifecycle_stage(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map tenure to lifecycle stages with churn-risk profiles."""
        if "tenure_months" in df.columns:
            conditions = [
                df["tenure_months"] <= 1,
                df["tenure_months"] <= 3,
                df["tenure_months"] <= 6,
                df["tenure_months"] <= 12,
                df["tenure_months"] <= 24,
                df["tenure_months"] <= 48,
            ]
            choices = [0, 1, 2, 3, 4, 5]  # onboarding, early, growth, established, mature, veteran

            df["lifecycle_stage"] = np.select(conditions, choices, default=5).astype(float)

            df["is_onboarding"] = (df["tenure_months"] <= 3).astype(int)
            df["is_renewal_risk"] = (
                (df["tenure_months"] % 12 >= 10) & (df["tenure_months"] % 12 <= 12)
            ).astype(int)

        return df

    def _contract_urgency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Time-based contract renewal urgency signals."""
        if "contract_renewal_days_remaining" in df.columns:
            df["renewal_urgency"] = np.exp(
                -df["contract_renewal_days_remaining"] / 30.0
            ).clip(0, 1)

            df["is_renewal_imminent"] = (
                df["contract_renewal_days_remaining"] <= 30
            ).astype(int)

            df["is_renewal_soon"] = (
                df["contract_renewal_days_remaining"] <= 90
            ).astype(int)

        return df

    def _payment_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Payment health trend features."""
        if "failed_payments_3m" in df.columns and "overage_charges_3m" in df.columns:
            df["payment_health_score"] = (
                1.0
                - 0.6 * (df["failed_payments_3m"].clip(0, 5) / 5.0)
                - 0.4 * (df["overage_charges_3m"].clip(0, 500) / 500.0)
            ).clip(0, 1)

            df["is_payment_troubled"] = (
                (df["failed_payments_3m"] >= 2) | (df["overage_charges_3m"] > 100)
            ).astype(int)

        return df

    def _recency_decay(self, df: pd.DataFrame) -> pd.DataFrame:
        """Exponential decay features for recency signals."""
        decay_configs = [
            ("days_since_last_login", "login_recency_decay", 14.0),
            ("days_since_last_support", "support_recency_decay", 30.0),
        ]
        for col, new_col, half_life in decay_configs:
            if col in df.columns:
                df[new_col] = np.exp(-np.log(2) * df[col] / half_life).clip(0, 1)

        return df

    def _activity_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Measures how consistent the customer's activity pattern is."""
        if "login_frequency_30d" in df.columns and "login_frequency_90d" in df.columns:
            monthly_rate = df["login_frequency_90d"] / 3.0
            diff = abs(df["login_frequency_30d"] - monthly_rate)
            df["activity_consistency"] = (
                1.0 - diff / monthly_rate.clip(lower=1)
            ).clip(0, 1)

        return df

    @staticmethod
    def _count_new(df: pd.DataFrame) -> int:
        temporal_cols = [
            "engagement_velocity", "engagement_acceleration",
            "is_engagement_declining", "is_engagement_surging",
            "support_velocity", "support_intensity", "is_support_escalating",
            "login_gap_ratio", "is_overdue_login", "login_recency_score",
            "lifecycle_stage", "is_onboarding", "is_renewal_risk",
            "renewal_urgency", "is_renewal_imminent", "is_renewal_soon",
            "payment_health_score", "is_payment_troubled",
            "login_recency_decay", "support_recency_decay",
            "activity_consistency",
        ]
        return sum(1 for c in temporal_cols if c in df.columns)
