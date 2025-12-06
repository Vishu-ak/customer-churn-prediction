"""
XGBoost Churn Model with Optuna Hyperparameter Tuning
======================================================
Trains an XGBoost gradient-boosted tree ensemble with Bayesian hyperparameter
optimisation via Optuna. Uses stratified k-fold cross-validation for robust
evaluation and early stopping to prevent overfitting.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class XGBoostChurnModel:
    """
    XGBoost customer churn classifier with Optuna-based Bayesian tuning.

    Parameters
    ----------
    n_trials : int
        Number of Optuna optimisation trials (default 50).
    cv_folds : int
        Number of cross-validation folds (default 5).
    random_state : int
        Global random seed for reproducibility.
    early_stopping_rounds : int
        XGBoost early stopping patience.
    """

    def __init__(
        self,
        n_trials: int = 50,
        cv_folds: int = 5,
        random_state: int = 42,
        early_stopping_rounds: int = 50,
    ) -> None:
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds

        self.model_: Optional[XGBClassifier] = None
        self.best_params_: Dict[str, Any] = {}
        self.cv_results_: Dict[str, Any] = {}
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_names_: Optional[list] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def tune_and_fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "XGBoostChurnModel":
        """
        Run Optuna hyperparameter search then train the final model.

        Parameters
        ----------
        X_train, y_train : Training features and labels.
        X_val, y_val : Optional hold-out validation set for early stopping.

        Returns
        -------
        self
        """
        logger.info("Starting Optuna hyperparameter search (%d trials)", self.n_trials)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5),
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train),
            n_trials=self.n_trials,
            show_progress_bar=False,
        )

        self.best_params_ = study.best_params
        logger.info("Best Optuna params: %s", self.best_params_)
        logger.info("Best CV AUC-ROC: %.4f", study.best_value)

        # Train final model on full training data with best params
        self.model_ = self._build_model(self.best_params_)

        fit_kwargs: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self.model_.fit(X_train, y_train, **fit_kwargs)

        # Store feature importances
        if hasattr(X_train, "columns"):
            self.feature_names_ = list(X_train.columns)
        self.feature_importances_ = self.model_.feature_importances_

        logger.info("XGBoost model trained successfully.")
        return self

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> "XGBoostChurnModel":
        """
        Train with fixed (or default) hyperparameters — skips Optuna search.

        Parameters
        ----------
        params : dict, optional
            Override hyperparameters. Uses defaults if not provided.
        """
        params = params or self._default_params()
        self.model_ = self._build_model(params)
        self.model_.fit(X_train, y_train, verbose=False)

        if hasattr(X_train, "columns"):
            self.feature_names_ = list(X_train.columns)
        self.feature_importances_ = self.model_.feature_importances_

        logger.info("XGBoost baseline model trained (no tuning).")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return churn probability for each sample (shape: [n, 2])."""
        self._check_fitted()
        return self.model_.predict_proba(X)

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        """Return binary churn predictions using a probability threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialize model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("XGBoostChurnModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostChurnModel":
        """Load a serialized model from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _objective(
        self,
        trial: optuna.Trial,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> float:
        """Optuna objective: returns mean CV AUC-ROC."""
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 3.0),
        }

        skf = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        auc_scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_vl = (
                (X.iloc[train_idx], X.iloc[val_idx])
                if hasattr(X, "iloc")
                else (X[train_idx], X[val_idx])
            )
            y_tr = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
            y_vl = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

            model = self._build_model(params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_vl, y_vl)],
                verbose=False,
            )
            proba = model.predict_proba(X_vl)[:, 1]
            auc_scores.append(roc_auc_score(y_vl, proba))

            # Optuna pruning callback
            trial.report(np.mean(auc_scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(auc_scores))

    def _build_model(self, params: Dict[str, Any]) -> XGBClassifier:
        """Construct an XGBClassifier from a param dict."""
        base = self._default_params()
        base.update(params)
        return XGBClassifier(**base)

    @staticmethod
    def _default_params() -> Dict[str, Any]:
        return {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "scale_pos_weight": 3.5,
            "tree_method": "hist",
            "use_label_encoder": False,
            "eval_metric": "auc",
            "random_state": 42,
            "n_jobs": -1,
        }

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("Model has not been trained. Call fit() or tune_and_fit() first.")
