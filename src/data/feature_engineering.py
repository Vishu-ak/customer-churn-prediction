"""
Feature Engineering Module
===========================
Constructs 40+ features for customer churn prediction from raw customer data.

Feature families:
  - RFM (Recency, Frequency, Monetary) scoring
  - Engagement score composites
  - Rolling / trend features
  - Interaction features (multiplicative / ratio)
  - Tenure-based bucketing
  - Risk flag binary features
  - Statistical normalizations (z-score, percentile)
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import zscore

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Builds derived features on top of raw customer attributes.

    Call :meth:`fit_transform` during training to both learn statistics (for
    z-scores, percentiles) and apply transformations.  Call :meth:`transform`
    at inference time to apply the same learned statistics.

    Parameters
    ----------
    recency_cap_days : int
        Maximum days-since-last-login before considering a user fully dormant.
    """

    def __init__(self, recency_cap_days: int = 180) -> None:
        self.recency_cap_days = recency_cap_days
        self._is_fitted = False
        # Statistics learned from training data
        self._monthly_charges_mean: float = 0.0
        self._monthly_charges_std: float = 1.0
        self._tenure_percentiles: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Learn statistics from training data."""
        self._monthly_charges_mean = df["monthly_charges"].mean()
        self._monthly_charges_std = df["monthly_charges"].std() or 1.0
        self._tenure_percentiles = np.percentile(
            df["tenure_months"].dropna(), np.arange(0, 101, 1)
        )
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering steps to a DataFrame."""
        df = df.copy()

        df = self._rfm_features(df)
        df = self._engagement_features(df)
        df = self._support_features(df)
        df = self._tenure_features(df)
        df = self._charge_features(df)
        df = self._login_features(df)
        df = self._interaction_features(df)
        df = self._risk_flags(df)
        df = self._statistical_normalizations(df)

        logger.info(
            "Feature engineering complete: %d features on %d rows",
            len(df.columns), len(df),
        )
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data, then transform."""
        return self.fit(df).transform(df)

    def get_feature_names(self) -> List[str]:
        """Return the list of all engineered feature names."""
        return [
            "rfm_recency_score", "rfm_frequency_score", "rfm_monetary_score",
            "rfm_composite_score", "engagement_score", "support_burden_score",
            "tenure_bucket", "charge_per_user", "charge_growth_rate",
            "login_trend_30_90", "adoption_tier", "payment_risk_score",
            "product_depth_score", "seats_utilization_rate",
            "monthly_charges_per_seat", "support_to_login_ratio",
            "days_since_login_norm", "tenure_x_adoption", "tenure_x_charges",
            "login_x_adoption", "nps_x_tenure", "high_support_flag",
            "low_adoption_flag", "dormant_user_flag", "at_risk_payment_flag",
            "rolling_login_trend", "rolling_support_trend",
            "monthly_charges_zscore", "tenure_percentile",
            "charges_per_month_tenure",
        ]

    # ------------------------------------------------------------------
    # Feature families
    # ------------------------------------------------------------------

    def _rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        RFM (Recency, Frequency, Monetary) scoring.

        Scores are on a 1–5 scale where 5 is best (least likely to churn).
        """
        def safe_qcut(series, labels_desc: bool = True):
            """qcut with fallback for small datasets or degenerate distributions."""
            s = series.clip(lower=0)
            n_unique = s.nunique()
            q = min(5, n_unique) if n_unique >= 2 else 2
            lbl_asc = list(range(1, q + 1))
            labels = list(reversed(lbl_asc)) if labels_desc else lbl_asc
            try:
                result = pd.qcut(s, q=q, labels=labels, duplicates="drop")
            except Exception:
                # Fallback: rank-based scoring
                result = pd.cut(
                    s, bins=q,
                    labels=labels if labels_desc else lbl_asc,
                    include_lowest=True,
                )
            return result.astype(float).fillna(labels[len(labels) // 2])

        # Recency: lower days_since_last_login → higher score
        df["rfm_recency_score"] = safe_qcut(
            df["days_since_last_login"].clip(0, self.recency_cap_days),
            labels_desc=True,
        )

        # Frequency: higher login_frequency_30d → higher score
        df["rfm_frequency_score"] = safe_qcut(
            df["login_frequency_30d"].clip(lower=0),
            labels_desc=False,
        )

        # Monetary: higher monthly_charges → higher score (more invested)
        df["rfm_monetary_score"] = safe_qcut(
            df["monthly_charges"].clip(lower=0),
            labels_desc=False,
        )

        # Composite: weighted average (recency most important)
        df["rfm_composite_score"] = (
            0.45 * df["rfm_recency_score"]
            + 0.30 * df["rfm_frequency_score"]
            + 0.25 * df["rfm_monetary_score"]
        )
        return df

    def _engagement_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite engagement score combining logins, feature adoption,
        and active users.
        """
        login_norm = df["login_frequency_30d"].clip(0, 100) / 100.0
        adoption_norm = df["feature_adoption_rate"].clip(0, 1)
        users_norm = (
            df["active_users_count"].clip(1, df["seats_total"].clip(lower=1))
            / df["seats_total"].clip(lower=1)
        )
        session_norm = df["avg_session_duration_min"].clip(0, 120) / 120.0

        df["engagement_score"] = (
            0.30 * login_norm
            + 0.35 * adoption_norm
            + 0.20 * users_norm
            + 0.15 * session_norm
        ).clip(0, 1)

        # Adoption tier (categorical bucket for tree splits)
        df["adoption_tier"] = pd.cut(
            df["feature_adoption_rate"],
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01],
            labels=[0, 1, 2, 3, 4],
            include_lowest=True,
        ).astype(float)

        return df

    def _support_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Support burden score and derived support metrics."""
        # Support burden: high tickets + recency of support = bad sign
        ticket_norm = df["support_tickets_last_3m"].clip(0, 20) / 20.0
        days_support_norm = (
            1.0 - df["days_since_last_support"].clip(0, 365) / 365.0
        )
        df["support_burden_score"] = (
            0.6 * ticket_norm + 0.4 * days_support_norm
        ).clip(0, 1)

        # Support to login ratio (high = frustrated customers)
        df["support_to_login_ratio"] = (
            df["support_tickets_last_3m"]
            / (df["login_frequency_30d"].clip(lower=1))
        ).clip(0, 10)

        return df

    def _tenure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tenure-based bucketing and related features."""
        df["tenure_bucket"] = pd.cut(
            df["tenure_months"],
            bins=[0, 3, 6, 12, 24, 48, 10000],
            labels=[0, 1, 2, 3, 4, 5],
            include_lowest=True,
        ).astype(float)

        # Charges per month × tenure (total value at stake)
        df["charges_per_month_tenure"] = (
            df["monthly_charges"] * df["tenure_months"]
        )

        # Tenure percentile (learned from training)
        if self._is_fitted and len(self._tenure_percentiles) > 0:
            df["tenure_percentile"] = df["tenure_months"].apply(
                lambda t: min(
                    1.0,
                    np.searchsorted(self._tenure_percentiles, t, side="left") / 100.0
                )
            )
        else:
            df["tenure_percentile"] = df["tenure_months"].rank(pct=True).clip(0, 1)

        return df

    def _charge_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Charge-related derived features."""
        # Charge per active user
        df["charge_per_user"] = (
            df["monthly_charges"] / df["active_users_count"].clip(lower=1)
        )

        # Monthly charge per seat
        df["monthly_charges_per_seat"] = (
            df["monthly_charges"] / df["seats_total"].clip(lower=1)
        )

        # Charge growth rate: (monthly_charges - total_charges/tenure) / monthly_charges
        avg_historical = df["total_charges"] / df["tenure_months"].clip(lower=1)
        df["charge_growth_rate"] = (
            (df["monthly_charges"] - avg_historical)
            / (avg_historical.clip(lower=1))
        ).clip(-2, 5)

        # Overage indicator
        df["payment_risk_score"] = (
            df["failed_payments_3m"].clip(0, 5) / 5.0
            + df["overage_charges_3m"].clip(0, 500) / 500.0
        ).clip(0, 1) / 2.0

        return df

    def _login_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Login trend and normalized recency features."""
        # Login trend: positive = increasing engagement (30d vs 90d/3 rate)
        monthly_rate_from_90 = df["login_frequency_90d"] / 3.0
        df["login_trend_30_90"] = (
            df["login_frequency_30d"] - monthly_rate_from_90
        )

        # Rolling login trend (30d vs 90d normalized)
        df["rolling_login_trend"] = (
            (df["login_frequency_30d"] - monthly_rate_from_90)
            / (monthly_rate_from_90.clip(lower=1))
        ).clip(-2, 2)

        # Rolling support trend (tickets per month)
        df["rolling_support_trend"] = df["support_tickets_last_3m"] / 3.0

        # Normalized days since last login
        df["days_since_login_norm"] = (
            df["days_since_last_login"].clip(0, self.recency_cap_days)
            / self.recency_cap_days
        )

        return df

    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Multiplicative interaction features."""
        df["tenure_x_adoption"] = (
            df["tenure_months"] * df["feature_adoption_rate"]
        )
        df["tenure_x_charges"] = (
            df["tenure_months"] * df["monthly_charges"] / 1000.0
        )
        df["login_x_adoption"] = (
            df["login_frequency_30d"] * df["feature_adoption_rate"]
        )
        df["nps_x_tenure"] = df["nps_score"] * df["tenure_months"]

        # Product depth: number of products × adoption rate
        df["product_depth_score"] = (
            df["num_products_used"] * df["feature_adoption_rate"]
        )

        # Seat utilization
        df["seats_utilization_rate"] = (
            df["seats_used"] / df["seats_total"].clip(lower=1)
        ).clip(0, 1)

        return df

    def _risk_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Binary risk flag features."""
        df["high_support_flag"] = (
            df["support_tickets_last_3m"] >= 5
        ).astype(int)

        df["low_adoption_flag"] = (
            df["feature_adoption_rate"] < 0.2
        ).astype(int)

        df["dormant_user_flag"] = (
            df["days_since_last_login"] >= 30
        ).astype(int)

        df["at_risk_payment_flag"] = (
            df["failed_payments_3m"] >= 2
        ).astype(int)

        return df

    def _statistical_normalizations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Z-score and percentile normalizations using training statistics."""
        # Monthly charges z-score
        df["monthly_charges_zscore"] = (
            (df["monthly_charges"] - self._monthly_charges_mean)
            / self._monthly_charges_std
        ).clip(-4, 4)

        return df
