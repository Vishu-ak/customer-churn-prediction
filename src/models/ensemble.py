"""
Stacking Ensemble Model
========================
Combines XGBoost + Random Forest + Logistic Regression base estimators
in a stacking architecture with a logistic regression meta-learner.

The stacking ensemble uses out-of-fold (OOF) predictions as meta-features,
preventing data leakage from the base models into the meta-learner.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from .xgboost_model import XGBoostChurnModel
from .random_forest import RandomForestChurnModel

logger = logging.getLogger(__name__)


class EnsembleModel:
    """
    Stacking ensemble: XGBoost + Random Forest + Logistic Regression.

    Architecture:
      - Level 0: XGBoost (gradient boosting), Random Forest (bagging),
                 Logistic Regression (linear baseline)
      - Level 1: Logistic Regression meta-learner trained on OOF predictions

    Parameters
    ----------
    cv_folds : int
        Folds for generating OOF meta-features.
    random_state : int
        Random seed.
    """

    def __init__(self, cv_folds: int = 5, random_state: int = 42) -> None:
        self.cv_folds = cv_folds
        self.random_state = random_state

        # Base estimators (fitted on full training data after OOF pass)
        self.xgb_model_: Optional[XGBoostChurnModel] = None
        self.rf_model_: Optional[RandomForestChurnModel] = None
        self.lr_model_: Optional[LogisticRegression] = None

        # Meta-learner
        self.meta_learner_: Optional[LogisticRegression] = None

        self.oof_auc_: float = 0.0
        self.is_fitted_: bool = False
        self.feature_names_: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        xgb_params: Optional[Dict] = None,
        rf_params: Optional[Dict] = None,
    ) -> "EnsembleModel":
        """
        Train the stacking ensemble.

        Step 1: Generate out-of-fold predictions from each base model.
        Step 2: Train meta-learner on OOF predictions.
        Step 3: Refit all base models on the full training set.

        Parameters
        ----------
        X_train, y_train : Training data.
        xgb_params : dict, optional
            Override XGBoost params.
        rf_params : dict, optional
            Override RF params.

        Returns
        -------
        self
        """
        X = X_train.values if hasattr(X_train, "values") else X_train
        y = y_train.values if hasattr(y_train, "values") else y_train

        if hasattr(X_train, "columns"):
            self.feature_names_ = list(X_train.columns)

        # ----------------------------------------------------------
        # Step 1: OOF predictions for meta-features
        # ----------------------------------------------------------
        logger.info("Generating OOF predictions for stacking (%d folds)...", self.cv_folds)
        skf = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        n = len(y)
        oof_xgb = np.zeros(n)
        oof_rf = np.zeros(n)
        oof_lr = np.zeros(n)

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_vl = X[tr_idx], X[val_idx]
            y_tr, y_vl = y[tr_idx], y[val_idx]

            # XGBoost
            xgb = XGBoostChurnModel(n_trials=0, random_state=self.random_state)
            xgb.fit(X_tr, y_tr, params=xgb_params)
            oof_xgb[val_idx] = xgb.predict_proba(X_vl)[:, 1]

            # Random Forest
            rf = RandomForestChurnModel(random_state=self.random_state)
            rf.fit(X_tr, y_tr, run_cv=False)
            oof_rf[val_idx] = rf.predict_proba(X_vl)[:, 1]

            # Logistic Regression
            lr = LogisticRegression(
                C=1.0, max_iter=1000, solver="lbfgs",
                class_weight="balanced", random_state=self.random_state
            )
            lr.fit(X_tr, y_tr)
            oof_lr[val_idx] = lr.predict_proba(X_vl)[:, 1]

            fold_auc = roc_auc_score(y_vl, (oof_xgb[val_idx] + oof_rf[val_idx]) / 2)
            logger.info("  Fold %d ensemble AUC: %.4f", fold + 1, fold_auc)

        # ----------------------------------------------------------
        # Step 2: Train meta-learner on OOF predictions
        # ----------------------------------------------------------
        meta_X = np.column_stack([oof_xgb, oof_rf, oof_lr])
        self.meta_learner_ = LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=self.random_state
        )
        self.meta_learner_.fit(meta_X, y)
        meta_proba = self.meta_learner_.predict_proba(meta_X)[:, 1]
        self.oof_auc_ = roc_auc_score(y, meta_proba)
        logger.info("Stacking OOF AUC-ROC: %.4f", self.oof_auc_)

        # ----------------------------------------------------------
        # Step 3: Refit base models on full training data
        # ----------------------------------------------------------
        logger.info("Refitting base models on full training set...")
        self.xgb_model_ = XGBoostChurnModel(n_trials=0, random_state=self.random_state)
        self.xgb_model_.fit(X, y, params=xgb_params)

        self.rf_model_ = RandomForestChurnModel(random_state=self.random_state)
        self.rf_model_.fit(X, y, run_cv=False)

        self.lr_model_ = LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=self.random_state
        )
        self.lr_model_.fit(X, y)

        self.is_fitted_ = True
        logger.info("Stacking ensemble training complete.")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict churn probabilities using the stacked meta-learner.

        Returns
        -------
        np.ndarray of shape [n, 2].
        """
        self._check_fitted()
        X_arr = X.values if hasattr(X, "values") else X

        p_xgb = self.xgb_model_.predict_proba(X_arr)[:, 1]
        p_rf = self.rf_model_.predict_proba(X_arr)[:, 1]
        p_lr = self.lr_model_.predict_proba(X_arr)[:, 1]

        meta_X = np.column_stack([p_xgb, p_rf, p_lr])
        return self.meta_learner_.predict_proba(meta_X)

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        """Return binary churn predictions."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def predict_all_models(
        self, X: pd.DataFrame | np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Return churn probabilities from all base models + ensemble."""
        self._check_fitted()
        X_arr = X.values if hasattr(X, "values") else X
        return {
            "xgboost": self.xgb_model_.predict_proba(X_arr)[:, 1],
            "random_forest": self.rf_model_.predict_proba(X_arr)[:, 1],
            "logistic_regression": self.lr_model_.predict_proba(X_arr)[:, 1],
            "ensemble": self.predict_proba(X_arr)[:, 1],
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("EnsembleModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "EnsembleModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("Ensemble not fitted. Call fit() first.")
