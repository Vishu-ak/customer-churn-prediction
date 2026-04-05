"""
Neural Network Churn Model
============================
A feed-forward neural network for churn prediction using sklearn's
MLPClassifier. Provides a deep learning baseline without requiring
PyTorch/TensorFlow as hard dependencies.

Architecture:
  Input → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Sigmoid

Includes dropout regularisation via alpha (L2 penalty) and early stopping.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class NeuralNetworkChurnModel:
    """
    Multi-layer perceptron churn classifier.

    Wraps sklearn's MLPClassifier with standardized preprocessing
    and cross-validated evaluation.
    """

    def __init__(
        self,
        hidden_layers: tuple = (128, 64, 32),
        max_iter: int = 300,
        random_state: int = 42,
        cv_folds: int = 5,
        early_stopping: bool = True,
        learning_rate_init: float = 0.001,
        alpha: float = 0.001,
    ) -> None:
        self.hidden_layers = hidden_layers
        self.max_iter = max_iter
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.early_stopping = early_stopping
        self.learning_rate_init = learning_rate_init
        self.alpha = alpha

        self.model_: Optional[MLPClassifier] = None
        self.scaler_: Optional[StandardScaler] = None
        self.cv_auc_scores_: List[float] = []
        self.feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        run_cv: bool = True,
    ) -> "NeuralNetworkChurnModel":
        """Train the neural network with optional CV evaluation."""
        if hasattr(X_train, "columns"):
            self.feature_names_ = list(X_train.columns)

        X = X_train.values if hasattr(X_train, "values") else X_train
        y = y_train.values if hasattr(y_train, "values") else y_train

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        if run_cv:
            logger.info("Running %d-fold CV for Neural Network...", self.cv_folds)
            skf = StratifiedKFold(
                n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
            )
            for fold, (tr_idx, vl_idx) in enumerate(skf.split(X_scaled, y)):
                model = self._build_model()
                model.fit(X_scaled[tr_idx], y[tr_idx])
                proba = model.predict_proba(X_scaled[vl_idx])[:, 1]
                auc = roc_auc_score(y[vl_idx], proba)
                self.cv_auc_scores_.append(auc)
                logger.info("  Fold %d AUC: %.4f", fold + 1, auc)

            logger.info(
                "NN CV AUC: %.4f ± %.4f",
                np.mean(self.cv_auc_scores_),
                np.std(self.cv_auc_scores_),
            )

        logger.info("Fitting Neural Network on full training set...")
        self.model_ = self._build_model()
        self.model_.fit(X_scaled, y)
        logger.info("Neural Network trained: layers=%s", self.hidden_layers)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        self._check_fitted()
        X_arr = X.values if hasattr(X, "values") else X
        X_scaled = self.scaler_.transform(X_arr)
        return self.model_.predict_proba(X_scaled)

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("NeuralNetworkChurnModel saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetworkChurnModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    def _build_model(self) -> MLPClassifier:
        return MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            learning_rate="adaptive",
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            early_stopping=self.early_stopping,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=self.random_state,
        )

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call fit() first.")
