"""
Advanced Feature Selection
============================
Multiple feature selection strategies to identify the most predictive
features and reduce dimensionality:

  1. Mutual Information — nonlinear relevance scoring
  2. Recursive Feature Elimination (RFE) — wrapper method with tree models
  3. Boruta-style — all-relevant feature selection using shadow features
  4. Correlation-based — remove highly correlated redundant features
  5. Variance threshold — remove near-constant features
  6. Ensemble voting — combine multiple selectors for robust selection

The final selected features improve model generalization, reduce
overfitting, speed up training, and improve explainability.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)

logger = logging.getLogger(__name__)


class FeatureSelector:
    """
    Multi-strategy feature selection for churn prediction.

    Combines multiple selection methods and uses voting to determine
    the final feature set.

    Parameters
    ----------
    n_features_to_select : int or None
        Target number of features. If None, determined automatically.
    random_state : int
        Random seed.
    """

    def __init__(
        self,
        n_features_to_select: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        self.n_features_to_select = n_features_to_select
        self.random_state = random_state

        self.selected_features_: Optional[List[str]] = None
        self.feature_scores_: Optional[pd.DataFrame] = None
        self._is_fitted = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        methods: Optional[List[str]] = None,
    ) -> "FeatureSelector":
        """
        Run multiple feature selection methods and aggregate results.

        Parameters
        ----------
        X : pd.DataFrame
            Training features.
        y : pd.Series
            Target labels.
        methods : list of str, optional
            Selection methods to use. Default: all available.
        """
        methods = methods or [
            "mutual_information",
            "rfe",
            "boruta",
            "correlation",
            "variance",
        ]

        all_scores: Dict[str, Dict[str, float]] = {}

        if "mutual_information" in methods:
            all_scores["mi"] = self._mutual_information(X, y)

        if "rfe" in methods:
            all_scores["rfe"] = self._rfe_selection(X, y)

        if "boruta" in methods:
            all_scores["boruta"] = self._boruta_selection(X, y)

        if "correlation" in methods:
            all_scores["correlation"] = self._correlation_filter(X)

        if "variance" in methods:
            all_scores["variance"] = self._variance_filter(X)

        self.feature_scores_ = self._aggregate_scores(X.columns.tolist(), all_scores)

        n_select = self.n_features_to_select or max(10, len(X.columns) // 2)
        self.selected_features_ = (
            self.feature_scores_
            .nlargest(n_select, "aggregate_score")["feature"]
            .tolist()
        )

        self._is_fitted = True
        logger.info(
            "Feature selection complete: %d/%d features selected",
            len(self.selected_features_),
            len(X.columns),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select only the chosen features."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() first.")
        available = [f for f in self.selected_features_ if f in X.columns]
        return X[available]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_ranking(self) -> pd.DataFrame:
        """Return features sorted by aggregate importance score."""
        if self.feature_scores_ is None:
            raise RuntimeError("Call fit() first.")
        return self.feature_scores_.sort_values("aggregate_score", ascending=False)

    def _mutual_information(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Score features by mutual information with the target."""
        logger.info("Computing mutual information scores...")
        X_filled = X.fillna(0)
        mi_scores = mutual_info_classif(
            X_filled, y, discrete_features=False, random_state=self.random_state
        )
        max_mi = mi_scores.max() if mi_scores.max() > 0 else 1
        return {col: float(s / max_mi) for col, s in zip(X.columns, mi_scores)}

    def _rfe_selection(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Rank features using Recursive Feature Elimination with RF."""
        logger.info("Running RFE feature selection...")
        X_filled = X.fillna(0)
        estimator = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=self.random_state,
            n_jobs=-1,
        )
        n_select = max(5, len(X.columns) // 3)
        rfe = RFE(estimator, n_features_to_select=n_select, step=3)
        rfe.fit(X_filled, y)

        max_rank = rfe.ranking_.max()
        scores = {
            col: float(1.0 - (rank - 1) / max(max_rank - 1, 1))
            for col, rank in zip(X.columns, rfe.ranking_)
        }
        return scores

    def _boruta_selection(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Boruta-inspired all-relevant feature selection using shadow features.

        Creates shuffled copies of all features and checks if real features
        outperform their shadow counterparts.
        """
        logger.info("Running Boruta-style shadow feature selection...")
        X_filled = X.fillna(0)
        rng = np.random.default_rng(self.random_state)

        n_iterations = 20
        hit_counts = {col: 0 for col in X.columns}

        for _ in range(n_iterations):
            shadow = X_filled.copy()
            for col in shadow.columns:
                shadow[col] = rng.permutation(shadow[col].values)
            shadow.columns = [f"_shadow_{c}" for c in shadow.columns]

            combined = pd.concat([X_filled, shadow], axis=1)

            rf = RandomForestClassifier(
                n_estimators=50,
                max_depth=6,
                random_state=self.random_state,
                n_jobs=-1,
            )
            rf.fit(combined, y)
            importances = dict(zip(combined.columns, rf.feature_importances_))

            shadow_max = max(
                (v for k, v in importances.items() if k.startswith("_shadow_")),
                default=0.0,
            )
            for col in X.columns:
                if importances.get(col, 0) > shadow_max:
                    hit_counts[col] += 1

        return {col: count / n_iterations for col, count in hit_counts.items()}

    def _correlation_filter(self, X: pd.DataFrame, threshold: float = 0.95) -> Dict[str, float]:
        """
        Score features inversely by their max cross-correlation.
        Highly correlated features get lower scores (redundant).
        """
        logger.info("Computing correlation-based feature scores...")
        X_filled = X.fillna(0)
        corr_matrix = X_filled.corr().abs()

        scores = {}
        for col in X.columns:
            other_corrs = corr_matrix[col].drop(col, errors="ignore")
            max_corr = other_corrs.max() if len(other_corrs) > 0 else 0.0
            scores[col] = float(1.0 - min(max_corr, 1.0))

        return scores

    def _variance_filter(self, X: pd.DataFrame, threshold: float = 0.01) -> Dict[str, float]:
        """Score features by their variance (normalized)."""
        logger.info("Computing variance-based feature scores...")
        X_filled = X.fillna(0)
        variances = X_filled.var()
        max_var = variances.max() if variances.max() > 0 else 1
        return {col: float(min(v / max_var, 1.0)) for col, v in variances.items()}

    def _aggregate_scores(
        self,
        columns: List[str],
        all_scores: Dict[str, Dict[str, float]],
    ) -> pd.DataFrame:
        """Combine scores from all methods into a single ranking."""
        records = []
        for col in columns:
            row = {"feature": col}
            total = 0.0
            count = 0
            for method, scores in all_scores.items():
                s = scores.get(col, 0.0)
                row[method] = s
                total += s
                count += 1
            row["aggregate_score"] = total / max(count, 1)
            records.append(row)

        return pd.DataFrame(records).sort_values("aggregate_score", ascending=False).reset_index(drop=True)
