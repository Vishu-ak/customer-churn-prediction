"""
LightGBM Churn Model with Optuna Hyperparameter Tuning
=======================================================
Gradient boosted decision trees using the LightGBM framework, which offers
faster training and better memory efficiency than XGBoost on large datasets.
Includes Bayesian HPO via Optuna with early stopping.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class LightGBMChurnModel:
    """
    LightGBM customer churn classifier with optional Optuna tuning.

    Falls back gracefully if lightgbm is not installed.
    """

    def __init__(
        self,
        n_trials: int = 50,
        cv_folds: int = 5,
        random_state: int = 42,
        early_stopping_rounds: int = 50,
    ) -> None:
        if not LIGHTGBM_AVAILABLE:
            raise ImportError(
                "lightgbm is required. Install with: pip install lightgbm"
            )
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds

        self.model_: Optional[lgb.LGBMClassifier] = None
        self.best_params_: Dict[str, Any] = {}
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_names_: Optional[list] = None

    def tune_and_fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "LightGBMChurnModel":
        """Run Optuna HPO then train the final model."""
        logger.info("Starting LightGBM Optuna search (%d trials)", self.n_trials)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train),
            n_trials=self.n_trials,
            show_progress_bar=False,
        )

        self.best_params_ = study.best_params
        logger.info("Best LightGBM params: %s (AUC=%.4f)", self.best_params_, study.best_value)

        self.model_ = self._build_model(self.best_params_)

        fit_kwargs: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_metric"] = "auc"

        self.model_.fit(X_train, y_train, **fit_kwargs)
        self._store_importances(X_train)
        return self

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> "LightGBMChurnModel":
        """Train with fixed hyperparameters — skips Optuna."""
        params = params or self._default_params()
        self.model_ = self._build_model(params)
        self.model_.fit(X_train, y_train)
        self._store_importances(X_train)
        logger.info("LightGBM baseline model trained.")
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
        logger.info("LightGBMChurnModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMChurnModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    def _objective(self, trial: optuna.Trial, X, y) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 3.0, log=True),
        }

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        scores = []
        for fold, (tr_idx, vl_idx) in enumerate(skf.split(X, y)):
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else X[tr_idx]
            X_vl = X.iloc[vl_idx] if hasattr(X, "iloc") else X[vl_idx]
            y_tr = y.iloc[tr_idx] if hasattr(y, "iloc") else y[tr_idx]
            y_vl = y.iloc[vl_idx] if hasattr(y, "iloc") else y[vl_idx]

            model = self._build_model(params)
            model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], eval_metric="auc")
            scores.append(roc_auc_score(y_vl, model.predict_proba(X_vl)[:, 1]))
            trial.report(np.mean(scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    def _build_model(self, params: Dict[str, Any]) -> "lgb.LGBMClassifier":
        base = self._default_params()
        base.update(params)
        return lgb.LGBMClassifier(**base)

    @staticmethod
    def _default_params() -> Dict[str, Any]:
        return {
            "n_estimators": 500,
            "max_depth": 8,
            "num_leaves": 63,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "scale_pos_weight": 3.5,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }

    def _store_importances(self, X):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        self.feature_importances_ = self.model_.feature_importances_

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call fit() or tune_and_fit() first.")
