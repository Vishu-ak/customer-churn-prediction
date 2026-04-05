"""
Customer Lifetime Value (CLV) Prediction
==========================================
Estimates the expected lifetime revenue from each customer to prioritize
retention efforts on the highest-value accounts.

Two approaches:
  1. **Historical CLV** — simple sum/average of past charges projected forward
  2. **Predictive CLV** — ML model that predicts future revenue using behavioral
     features and churn probability as inputs.

The predictive approach trains a gradient-boosted regressor (XGBoost) on
features including:
  - Tenure and charge history
  - Engagement signals
  - Churn probability (from the churn model)
  - Contract & plan characteristics

Output:
  - Estimated monthly revenue (next 12 months)
  - Total lifetime value estimate
  - CLV segment (platinum / gold / silver / bronze)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

CLV_TIERS = {
    "platinum": (10000, float("inf")),
    "gold": (5000, 10000),
    "silver": (1000, 5000),
    "bronze": (0, 1000),
}


class CLVPredictor:
    """
    Predicts Customer Lifetime Value using historical data and ML models.

    Parameters
    ----------
    prediction_horizon_months : int
        How far into the future to project CLV (default: 12 months).
    discount_rate : float
        Monthly discount rate for NPV calculation (default: 0.01 = 1%/month).
    random_state : int
        Random seed.
    """

    def __init__(
        self,
        prediction_horizon_months: int = 12,
        discount_rate: float = 0.01,
        random_state: int = 42,
    ) -> None:
        self.prediction_horizon_months = prediction_horizon_months
        self.discount_rate = discount_rate
        self.random_state = random_state

        self.model_: Optional[GradientBoostingRegressor] = None
        self.scaler_: Optional[StandardScaler] = None
        self.feature_names_: Optional[List[str]] = None
        self.cv_metrics_: Dict[str, float] = {}
        self._is_fitted = False

    def compute_historical_clv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute historical CLV using tenure and charge data.

        Estimates future value by projecting current monthly charges forward,
        adjusted by the customer's survival probability (1 - churn_probability).

        Returns a copy of df with added CLV columns.
        """
        result = df.copy()

        result["avg_monthly_revenue"] = np.where(
            result["tenure_months"] > 0,
            result["total_charges"] / result["tenure_months"],
            result["monthly_charges"],
        )

        churn_prob = result.get("churn_probability", pd.Series(0.22, index=result.index))

        monthly_retention = 1 - churn_prob / 12.0

        projected_revenue = np.zeros(len(result))
        for month in range(1, self.prediction_horizon_months + 1):
            survival = monthly_retention ** month
            discount = 1 / (1 + self.discount_rate) ** month
            projected_revenue += result["avg_monthly_revenue"] * survival * discount

        result["historical_clv"] = result["total_charges"] + projected_revenue
        result["projected_monthly_revenue"] = result["avg_monthly_revenue"] * monthly_retention
        result["clv_tier"] = result["historical_clv"].apply(self._assign_tier)

        logger.info(
            "Historical CLV computed: median=%.0f, mean=%.0f",
            result["historical_clv"].median(),
            result["historical_clv"].mean(),
        )
        return result

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        run_cv: bool = True,
    ) -> "CLVPredictor":
        """
        Train a predictive CLV model.

        Parameters
        ----------
        X_train : pd.DataFrame
            Feature matrix (should include engagement, usage, and charge features).
        y_train : pd.Series
            Target: actual total revenue or projected CLV.
        """
        self.feature_names_ = list(X_train.columns)
        X = X_train.values
        y = y_train.values

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        if run_cv:
            logger.info("Running 5-fold CV for CLV model...")
            kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            mae_scores, r2_scores = [], []
            for tr_idx, vl_idx in kf.split(X_scaled, y):
                model = self._build_model()
                model.fit(X_scaled[tr_idx], y[tr_idx])
                preds = model.predict(X_scaled[vl_idx])
                mae_scores.append(mean_absolute_error(y[vl_idx], preds))
                r2_scores.append(r2_score(y[vl_idx], preds))

            self.cv_metrics_ = {
                "mae_mean": float(np.mean(mae_scores)),
                "mae_std": float(np.std(mae_scores)),
                "r2_mean": float(np.mean(r2_scores)),
                "r2_std": float(np.std(r2_scores)),
            }
            logger.info(
                "CLV CV MAE: %.2f ± %.2f, R²: %.4f ± %.4f",
                self.cv_metrics_["mae_mean"],
                self.cv_metrics_["mae_std"],
                self.cv_metrics_["r2_mean"],
                self.cv_metrics_["r2_std"],
            )

        self.model_ = self._build_model()
        self.model_.fit(X_scaled, y)
        self._is_fitted = True
        logger.info("CLV predictor trained.")
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict CLV for new customers."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() first.")

        X_scaled = self.scaler_.transform(X.values)
        predicted_clv = self.model_.predict(X_scaled)

        result = pd.DataFrame({
            "predicted_clv": predicted_clv,
            "clv_tier": [self._assign_tier(v) for v in predicted_clv],
        }, index=X.index)

        return result

    def get_top_value_customers(
        self,
        df: pd.DataFrame,
        clv_column: str = "historical_clv",
        top_n: int = 100,
    ) -> pd.DataFrame:
        """Return the top N highest-CLV customers."""
        return df.nlargest(top_n, clv_column)

    def get_at_risk_high_value(
        self,
        df: pd.DataFrame,
        clv_column: str = "historical_clv",
        churn_column: str = "churn_probability",
        clv_threshold: float = 5000,
        churn_threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Identify high-value customers with high churn risk.
        These are the priority targets for retention intervention.
        """
        if churn_column not in df.columns or clv_column not in df.columns:
            raise ValueError(f"Required columns not found: {clv_column}, {churn_column}")

        mask = (df[clv_column] >= clv_threshold) & (df[churn_column] >= churn_threshold)
        return df[mask].sort_values(churn_column, ascending=False)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("CLVPredictor saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "CLVPredictor":
        with open(path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def _assign_tier(clv: float) -> str:
        for tier, (low, high) in CLV_TIERS.items():
            if low <= clv < high:
                return tier
        return "bronze"

    def _build_model(self) -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=self.random_state,
        )
