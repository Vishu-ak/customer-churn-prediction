"""
Model Training Pipeline
========================
Orchestrates the complete training workflow:
  1. Load and validate data
  2. Feature engineering
  3. Preprocessing
  4. Train all models (XGBoost, RF, Ensemble)
  5. Evaluate and compare
  6. Save artifacts to the model registry

Designed for CLI usage (see scripts/train.py) and importable for
programmatic access in notebooks.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from ..data.loader import DataLoader
from ..data.preprocessor import DataPreprocessor
from ..data.feature_engineering import FeatureEngineer
from .xgboost_model import XGBoostChurnModel
from .random_forest import RandomForestChurnModel
from .ensemble import EnsembleModel
from ..evaluation.metrics import ChurnMetrics

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Orchestrates the full model training pipeline.

    Parameters
    ----------
    config_path : str or Path
        Path to config/config.yaml.
    output_dir : str or Path
        Directory to save model artifacts and metrics.
    """

    def __init__(
        self,
        config_path: str | Path = "config/config.yaml",
        output_dir: str | Path = "models/registry/",
    ) -> None:
        self.config_path = Path(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)

        self.metrics_evaluator = ChurnMetrics()
        self.results_: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # Main pipeline entry point
    # ------------------------------------------------------------------

    def run(
        self,
        data_path: Optional[str | Path] = None,
        tune_xgb: bool = True,
        train_ensemble: bool = True,
    ) -> Dict[str, Dict]:
        """
        Execute the full training pipeline.

        Parameters
        ----------
        data_path : str or Path, optional
            Override the data path from config.
        tune_xgb : bool
            If True, run Optuna hyperparameter search for XGBoost.
        train_ensemble : bool
            If True, train the stacking ensemble.

        Returns
        -------
        dict mapping model_name → evaluation metrics.
        """
        start = time.time()
        logger.info("=" * 60)
        logger.info("Starting customer churn training pipeline")
        logger.info("=" * 60)

        # ----------------------------------------------------------
        # 1. Load data
        # ----------------------------------------------------------
        path = data_path or self.config["paths"]["raw_data"]
        loader = DataLoader(self.config_path)
        df = loader.load(path)

        split_cfg = self.config["splits"]
        train_df, val_df, test_df = loader.split(
            df,
            test_size=split_cfg["test_size"],
            val_size=split_cfg["val_size"],
            random_state=self.config["project"]["random_seed"],
        )

        # ----------------------------------------------------------
        # 2. Feature engineering
        # ----------------------------------------------------------
        logger.info("Running feature engineering...")
        fe = FeatureEngineer()
        train_df = fe.fit_transform(train_df)
        val_df = fe.transform(val_df)
        test_df = fe.transform(test_df)

        # Save fitted feature engineer
        import pickle
        fe_path = self.output_dir / "feature_engineer.pkl"
        with open(fe_path, "wb") as f:
            pickle.dump(fe, f)

        # ----------------------------------------------------------
        # 3. Preprocessing
        # ----------------------------------------------------------
        logger.info("Fitting preprocessor...")
        preprocessor = DataPreprocessor(scale_features=False)
        X_train, y_train = preprocessor.fit_transform(train_df)
        X_val, y_val = preprocessor.transform(val_df)
        X_test, y_test = preprocessor.transform(test_df)
        preprocessor.save(self.output_dir / "preprocessor.pkl")

        # Convert to DataFrames to keep feature names
        feature_names = preprocessor.get_feature_names()
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train, columns=feature_names)
            X_val = pd.DataFrame(X_val, columns=feature_names)
            X_test = pd.DataFrame(X_test, columns=feature_names)

        # ----------------------------------------------------------
        # 4. Train XGBoost
        # ----------------------------------------------------------
        logger.info("Training XGBoost model...")
        xgb_cfg = self.config["xgboost"]
        xgb_model = XGBoostChurnModel(
            n_trials=xgb_cfg["optuna_trials"] if tune_xgb else 0,
            cv_folds=xgb_cfg["cv_folds"],
            random_state=self.config["project"]["random_seed"],
            early_stopping_rounds=xgb_cfg["early_stopping_rounds"],
        )
        if tune_xgb:
            xgb_model.tune_and_fit(X_train, y_train, X_val, y_val)
        else:
            xgb_model.fit(X_train, y_train)

        xgb_model.save(self.output_dir / "xgboost_model.pkl")
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        self.results_["xgboost"] = self.metrics_evaluator.compute_all(y_test, xgb_proba)
        logger.info("XGBoost test metrics: %s", self.results_["xgboost"])

        # ----------------------------------------------------------
        # 5. Train Random Forest
        # ----------------------------------------------------------
        logger.info("Training Random Forest model...")
        rf_model = RandomForestChurnModel(
            random_state=self.config["project"]["random_seed"]
        )
        rf_model.fit(X_train, y_train)
        rf_model.save(self.output_dir / "random_forest_model.pkl")
        rf_proba = rf_model.predict_proba(X_test)[:, 1]
        self.results_["random_forest"] = self.metrics_evaluator.compute_all(y_test, rf_proba)
        logger.info("RF test metrics: %s", self.results_["random_forest"])

        # ----------------------------------------------------------
        # 6. Train Stacking Ensemble
        # ----------------------------------------------------------
        if train_ensemble:
            logger.info("Training stacking ensemble...")
            ensemble = EnsembleModel(
                cv_folds=self.config["ensemble"]["cv_folds"],
                random_state=self.config["project"]["random_seed"],
            )
            best_xgb_params = xgb_model.best_params_ if tune_xgb else None
            ensemble.fit(X_train, y_train, xgb_params=best_xgb_params)
            ensemble.save(self.output_dir / "ensemble_model.pkl")
            ens_proba = ensemble.predict_proba(X_test)[:, 1]
            self.results_["ensemble"] = self.metrics_evaluator.compute_all(y_test, ens_proba)
            logger.info("Ensemble test metrics: %s", self.results_["ensemble"])

        # ----------------------------------------------------------
        # 7. Save results summary
        # ----------------------------------------------------------
        self._save_results_summary()

        elapsed = time.time() - start
        logger.info("Pipeline completed in %.1f seconds", elapsed)
        return self.results_

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_results_summary(self) -> None:
        """Persist training results to JSON."""
        out = self.output_dir / "training_results.json"
        with open(out, "w") as f:
            json.dump(self.results_, f, indent=2)
        logger.info("Training results saved to %s", out)

    def print_results_table(self) -> None:
        """Print a formatted comparison table of all model metrics."""
        if not self.results_:
            logger.warning("No results to display. Run train() first.")
            return

        header = f"{'Model':<20} {'AUC-ROC':>8} {'PR-AUC':>8} {'F1':>8} {'Precision':>10} {'Recall':>8}"
        print("\n" + "=" * 65)
        print(header)
        print("-" * 65)
        for model_name, metrics in self.results_.items():
            row = (
                f"{model_name:<20} "
                f"{metrics.get('roc_auc', 0):>8.4f} "
                f"{metrics.get('pr_auc', 0):>8.4f} "
                f"{metrics.get('f1', 0):>8.4f} "
                f"{metrics.get('precision', 0):>10.4f} "
                f"{metrics.get('recall', 0):>8.4f}"
            )
            print(row)
        print("=" * 65 + "\n")
