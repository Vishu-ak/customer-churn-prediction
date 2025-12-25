"""
Random Forest Baseline Model
=============================
Implements a well-tuned Random Forest classifier as a strong baseline
for the churn prediction task.  Includes cross-validated training and
feature importance extraction compatible with SHAP.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

logger = logging.getLogger(__name__)


class RandomForestChurnModel:
    """
    Random Forest churn classifier.

    Parameters
    ----------
    n_estimators : int
        Number of trees in the forest.
    max_depth : int or None
        Maximum tree depth. None = grow until pure leaves.
    cv_folds : int
        Number of stratified CV folds for evaluation.
    random_state : int
        Global random seed.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = 15,
        cv_folds: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model_: Optional[RandomForestClassifier] = None
        self.cv_auc_scores_: List[float] = []
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_names_: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        run_cv: bool = True,
    ) -> "RandomForestChurnModel":
        """
        Train the Random Forest classifier.

        Parameters
        ----------
        X_train, y_train : Training data.
        run_cv : bool
            If True, run stratified CV and log AUC scores before final fit.

        Returns
        -------
        self
        """
        self.model_ = self._build_model()

        if run_cv:
            logger.info("Running %d-fold CV for Random Forest...", self.cv_folds)
            self.cv_auc_scores_ = list(
                cross_val_score(
                    self._build_model(),
                    X_train, y_train,
                    cv=StratifiedKFold(
                        n_splits=self.cv_folds,
                        shuffle=True,
                        random_state=self.random_state,
                    ),
                    scoring="roc_auc",
                    n_jobs=self.n_jobs,
                )
            )
            logger.info(
                "RF CV AUC-ROC: %.4f ± %.4f",
                np.mean(self.cv_auc_scores_),
                np.std(self.cv_auc_scores_),
            )

        logger.info("Fitting Random Forest on full training set...")
        self.model_.fit(X_train, y_train)

        if hasattr(X_train, "columns"):
            self.feature_names_ = list(X_train.columns)
        self.feature_importances_ = self.model_.feature_importances_

        logger.info("Random Forest trained: %d trees", self.n_estimators)
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return class probabilities (shape: [n, 2])."""
        self._check_fitted()
        return self.model_.predict_proba(X)

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        """Return binary predictions."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance_df(self) -> pd.DataFrame:
        """
        Return a sorted DataFrame of feature importances.

        Returns
        -------
        pd.DataFrame with columns ['feature', 'importance'].
        """
        self._check_fitted()
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.feature_importances_))]
        df = pd.DataFrame(
            {"feature": names, "importance": self.feature_importances_}
        ).sort_values("importance", ascending=False).reset_index(drop=True)
        return df

    def get_cv_summary(self) -> Dict[str, float]:
        """Return summary statistics for CV AUC-ROC scores."""
        if not self.cv_auc_scores_:
            return {}
        arr = np.array(self.cv_auc_scores_)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("RandomForestChurnModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestChurnModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call fit() first.")

