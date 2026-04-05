"""
CatBoost Churn Model
=====================
CatBoost gradient boosting with native categorical feature handling.
Particularly effective when raw categorical columns are passed directly
without label encoding.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


class CatBoostChurnModel:
    """
    CatBoost customer churn classifier with optional Optuna tuning.

    Handles categorical features natively without explicit encoding.
    """

    def __init__(
        self,
        n_trials: int = 50,
        cv_folds: int = 5,
        random_state: int = 42,
        cat_features: Optional[List[str]] = None,
    ) -> None:
        if not CATBOOST_AVAILABLE:
            raise ImportError(
                "catboost is required. Install with: pip install catboost"
            )
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.cat_features = cat_features or []

        self.model_: Optional[CatBoostClassifier] = None
        self.best_params_: Dict[str, Any] = {}
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_names_: Optional[list] = None

    def tune_and_fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "CatBoostChurnModel":
        logger.info("Starting CatBoost Optuna search (%d trials)", self.n_trials)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train),
            n_trials=self.n_trials,
            show_progress_bar=False,
        )

        self.best_params_ = study.best_params
        logger.info("Best CatBoost params: %s (AUC=%.4f)", self.best_params_, study.best_value)

        self.model_ = self._build_model(self.best_params_)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = (X_val, y_val)

        self.model_.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        self._store_importances(X_train)
        return self

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> "CatBoostChurnModel":
        params = params or self._default_params()
        self.model_ = self._build_model(params)
        self.model_.fit(X_train, y_train, verbose=False)
        self._store_importances(X_train)
        logger.info("CatBoost baseline model trained.")
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("CatBoostChurnModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "CatBoostChurnModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    def _objective(self, trial: optuna.Trial, X, y) -> float:
        params = {
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        scores = []
        for tr_idx, vl_idx in skf.split(X, y):
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else X[tr_idx]
            X_vl = X.iloc[vl_idx] if hasattr(X, "iloc") else X[vl_idx]
            y_tr = y.iloc[tr_idx] if hasattr(y, "iloc") else y[tr_idx]
            y_vl = y.iloc[vl_idx] if hasattr(y, "iloc") else y[vl_idx]

            model = self._build_model(params)
            model.fit(X_tr, y_tr, eval_set=(X_vl, y_vl), verbose=False)
            scores.append(roc_auc_score(y_vl, model.predict_proba(X_vl)[:, 1]))

        return float(np.mean(scores))

    def _build_model(self, params: Dict[str, Any]) -> "CatBoostClassifier":
        base = self._default_params()
        base.update(params)
        return CatBoostClassifier(**base)

    def _default_params(self) -> Dict[str, Any]:
        return {
            "iterations": 500,
            "depth": 6,
            "learning_rate": 0.05,
            "l2_leaf_reg": 3.0,
            "auto_class_weights": "Balanced",
            "random_seed": self.random_state,
            "verbose": False,
            "allow_writing_files": False,
        }

    def _store_importances(self, X):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        self.feature_importances_ = np.array(self.model_.get_feature_importance())

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call fit() first.")
