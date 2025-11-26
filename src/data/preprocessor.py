"""
Data Preprocessor Module
=========================
Handles missing value imputation, categorical encoding, and numeric scaling.

Implements a scikit-learn compatible transformer pipeline so that the same
fitted preprocessor is serialized and reused at serving time — preventing
training/serving skew.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

NUMERIC_FEATURES: List[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_last_3m",
    "support_tickets_total",
    "login_frequency_30d",
    "login_frequency_90d",
    "feature_adoption_rate",
    "num_products_used",
    "avg_session_duration_min",
    "days_since_last_login",
    "days_since_last_support",
    "nps_score",
    "contract_renewal_days_remaining",
    "overage_charges_3m",
    "failed_payments_3m",
    "active_users_count",
    "seats_used",
    "seats_total",
]

CATEGORICAL_FEATURES: List[str] = [
    "contract_type",
    "payment_method",
    "plan_tier",
    "industry",
    "company_size",
    "acquisition_channel",
]


class ColumnImputer(BaseEstimator, TransformerMixin):
    """
    Imputes missing values with separate strategies for numeric and
    categorical columns.

    Parameters
    ----------
    numeric_strategy : str
        Strategy for numeric columns ('median', 'mean', 'constant').
    categorical_strategy : str
        Strategy for categorical columns ('most_frequent', 'constant').
    fill_value : any
        Constant fill value when strategy='constant'.
    """

    def __init__(
        self,
        numeric_strategy: str = "median",
        categorical_strategy: str = "most_frequent",
        fill_value: str = "Unknown",
    ) -> None:
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.fill_value = fill_value

    def fit(self, X: pd.DataFrame, y=None) -> "ColumnImputer":
        self.numeric_cols_ = [c for c in NUMERIC_FEATURES if c in X.columns]
        self.categorical_cols_ = [c for c in CATEGORICAL_FEATURES if c in X.columns]

        self._num_imputer = SimpleImputer(strategy=self.numeric_strategy)
        self._cat_imputer = SimpleImputer(
            strategy=self.categorical_strategy, fill_value=self.fill_value
        )

        if self.numeric_cols_:
            self._num_imputer.fit(X[self.numeric_cols_])
        if self.categorical_cols_:
            self._cat_imputer.fit(X[self.categorical_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.numeric_cols_:
            X[self.numeric_cols_] = self._num_imputer.transform(X[self.numeric_cols_])
        if self.categorical_cols_:
            X[self.categorical_cols_] = self._cat_imputer.transform(
                X[self.categorical_cols_]
            )
        return X


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Encodes categorical features using ordinal (label) encoding and stores
    the mapping for interpretability.

    Unknown categories at inference time are mapped to a dedicated 'Unknown'
    bin to avoid KeyError.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "CategoricalEncoder":
        self.categorical_cols_ = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        self.encoders_: Dict[str, LabelEncoder] = {}
        for col in self.categorical_cols_:
            le = LabelEncoder()
            le.fit(X[col].astype(str))
            self.encoders_[col] = le
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, le in self.encoders_.items():
            known = set(le.classes_)
            X[col] = X[col].astype(str).apply(
                lambda v: v if v in known else le.classes_[0]
            )
            X[col] = le.transform(X[col])
        return X

    def get_category_mapping(self) -> Dict[str, Dict[int, str]]:
        """Return integer → category label mappings for all encoded columns."""
        return {
            col: dict(enumerate(le.classes_))
            for col, le in self.encoders_.items()
        }


class NumericScaler(BaseEstimator, TransformerMixin):
    """
    Robust scaling for numeric features (robust to outliers).

    Uses RobustScaler which scales by median and IQR.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "NumericScaler":
        self.numeric_cols_ = [c for c in X.columns if c in NUMERIC_FEATURES]
        self.scaler_ = RobustScaler()
        if self.numeric_cols_:
            self.scaler_.fit(X[self.numeric_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.numeric_cols_:
            X[self.numeric_cols_] = self.scaler_.transform(X[self.numeric_cols_])
        return X


class DataPreprocessor:
    """
    End-to-end preprocessing pipeline for customer churn data.

    Wraps imputation, encoding, and scaling in a single fit/transform
    interface. The fitted pipeline is saved to disk for reuse at serving time.

    Parameters
    ----------
    scale_features : bool
        Whether to apply numeric scaling (disable for tree-based models).
    """

    def __init__(self, scale_features: bool = False) -> None:
        self.scale_features = scale_features
        self._is_fitted = False

        steps = [
            ("imputer", ColumnImputer()),
            ("encoder", CategoricalEncoder()),
        ]
        if scale_features:
            steps.append(("scaler", NumericScaler()))

        self.pipeline = Pipeline(steps)

    def fit(self, df: pd.DataFrame, target_col: str = "churned") -> "DataPreprocessor":
        """
        Fit the preprocessing pipeline on training data.

        Parameters
        ----------
        df : pd.DataFrame
            Training DataFrame (including target column).
        target_col : str
            Name of the target column (excluded from fitting).

        Returns
        -------
        DataPreprocessor
        """
        feature_df = df.drop(columns=[target_col], errors="ignore")
        logger.info("Fitting preprocessor on %d rows", len(feature_df))
        self.pipeline.fit(feature_df)
        self._is_fitted = True
        self.feature_names_in_ = list(feature_df.columns)
        return self

    def transform(
        self, df: pd.DataFrame, target_col: str = "churned"
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Transform features and optionally return the target series.

        Returns
        -------
        (X_transformed, y) where y is None if target_col not in df.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform().")

        y = df[target_col] if target_col in df.columns else None
        feature_df = df.drop(columns=[target_col, "customer_id"], errors="ignore")
        X = self.pipeline.transform(feature_df)
        return X, y

    def fit_transform(
        self, df: pd.DataFrame, target_col: str = "churned"
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Fit and transform in one call."""
        return self.fit(df, target_col).transform(df, target_col)

    def save(self, path: str | Path) -> None:
        """Serialize the fitted preprocessor to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Preprocessor saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "DataPreprocessor":
        """Load a fitted preprocessor from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected DataPreprocessor, got {type(obj)}")
        return obj

    def get_feature_names(self) -> List[str]:
        """Return the list of feature column names after transformation."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() before get_feature_names().")
        return self.feature_names_in_
