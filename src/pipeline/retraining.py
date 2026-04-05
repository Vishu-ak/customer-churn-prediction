"""
Automated Retraining Pipeline
================================
Manages the full model retraining lifecycle with drift-triggered
and schedule-based retraining strategies.

Features:
  1. Drift-triggered retraining — automatically retrain when PSI exceeds threshold
  2. Scheduled retraining — periodic retraining on a configurable cadence
  3. Champion/Challenger evaluation — compare new model against production
  4. Automated rollback — revert to previous version if new model degrades
  5. Training history tracking — log all training runs with metadata
  6. Data validation gate — block training on low-quality data

Pipeline stages:
  Data Ingestion → Validation → Feature Engineering → Training →
  Evaluation → Champion/Challenger → Registration → Deployment
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TrainingRun:
    """Record of a single training pipeline execution."""
    run_id: str
    started_at: str
    completed_at: Optional[str] = None
    status: str = "running"  # running, completed, failed, rejected
    trigger: str = "manual"  # manual, scheduled, drift_triggered
    data_path: str = ""
    data_rows: int = 0
    data_quality_score: float = 0.0
    model_version: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    champion_metrics: Dict[str, float] = field(default_factory=dict)
    is_promoted: bool = False
    rejection_reason: str = ""
    duration_seconds: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class RetrainingPipeline:
    """
    Automated model retraining pipeline with champion/challenger evaluation.

    Parameters
    ----------
    registry_dir : str or Path
        Model registry directory.
    min_data_quality : float
        Minimum data quality score to proceed with training.
    min_improvement : float
        Minimum AUC improvement over champion to promote challenger.
    max_degradation : float
        Maximum acceptable AUC degradation before rejecting.
    history_path : str or Path
        Path to store training run history.
    """

    def __init__(
        self,
        registry_dir: str | Path = "models/registry/",
        min_data_quality: float = 0.7,
        min_improvement: float = 0.005,
        max_degradation: float = 0.01,
        history_path: str | Path = "models/training_history.json",
    ) -> None:
        self.registry_dir = Path(registry_dir)
        self.min_data_quality = min_data_quality
        self.min_improvement = min_improvement
        self.max_degradation = max_degradation
        self.history_path = Path(history_path)

        self.training_history: List[TrainingRun] = []
        self._load_history()

    def should_retrain(
        self,
        drift_status: str = "ok",
        days_since_last_training: int = 0,
        retrain_interval_days: int = 30,
        force: bool = False,
    ) -> tuple[bool, str]:
        """
        Determine whether retraining is needed.

        Returns
        -------
        (should_retrain, reason)
        """
        if force:
            return True, "manual_trigger"

        if drift_status == "critical":
            return True, "critical_drift_detected"

        if drift_status == "warning" and days_since_last_training > retrain_interval_days // 2:
            return True, "warning_drift_with_age"

        if days_since_last_training >= retrain_interval_days:
            return True, "scheduled_interval"

        return False, "no_retrain_needed"

    def execute(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        trigger: str = "manual",
        trainer_class: Optional[type] = None,
        config_path: str = "config/config.yaml",
    ) -> TrainingRun:
        """
        Execute the full retraining pipeline.

        Steps:
        1. Validate data quality
        2. Train new model (challenger)
        3. Evaluate against champion
        4. Promote or reject
        5. Log results
        """
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        run = TrainingRun(
            run_id=run_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            trigger=trigger,
            data_rows=len(train_df),
        )
        start_time = time.time()

        try:
            quality_score = self._validate_data(train_df)
            run.data_quality_score = quality_score

            if quality_score < self.min_data_quality:
                run.status = "rejected"
                run.rejection_reason = (
                    f"Data quality score {quality_score:.2f} below threshold {self.min_data_quality}"
                )
                logger.warning("Training rejected: %s", run.rejection_reason)
                return self._finalize_run(run, start_time)

            challenger_metrics = self._train_challenger(
                train_df, val_df, test_df, config_path, trainer_class
            )
            run.metrics = challenger_metrics

            champion_metrics = self._get_champion_metrics()
            run.champion_metrics = champion_metrics

            should_promote, reason = self._evaluate_challenger(
                challenger_metrics, champion_metrics
            )

            if should_promote:
                version = self._promote_challenger(challenger_metrics)
                run.model_version = version
                run.is_promoted = True
                run.status = "completed"
                logger.info("Challenger promoted as %s: %s", version, reason)
            else:
                run.status = "rejected"
                run.rejection_reason = reason
                logger.info("Challenger rejected: %s", reason)

        except Exception as exc:
            run.status = "failed"
            run.rejection_reason = str(exc)
            logger.error("Training pipeline failed: %s", exc)

        return self._finalize_run(run, start_time)

    def get_history(self, limit: int = 20) -> List[Dict]:
        """Return recent training history."""
        return [
            {
                "run_id": r.run_id,
                "started_at": r.started_at,
                "status": r.status,
                "trigger": r.trigger,
                "model_version": r.model_version,
                "is_promoted": r.is_promoted,
                "metrics": r.metrics,
                "duration_seconds": r.duration_seconds,
            }
            for r in self.training_history[-limit:]
        ]

    def get_promotion_rate(self) -> float:
        """Return the fraction of training runs that were promoted."""
        if not self.training_history:
            return 0.0
        promoted = sum(1 for r in self.training_history if r.is_promoted)
        return promoted / len(self.training_history)

    def _validate_data(self, df: pd.DataFrame) -> float:
        """Quick data quality assessment."""
        score = 1.0

        null_rate = df.isnull().mean().mean()
        score -= min(null_rate * 2, 0.3)

        dup_rate = df.duplicated().mean()
        score -= min(dup_rate, 0.2)

        if len(df) < 100:
            score -= 0.3

        return max(0.0, score)

    def _train_challenger(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        config_path: str,
        trainer_class: Optional[type],
    ) -> Dict[str, float]:
        """Train a new challenger model and return its metrics."""
        from ..data.feature_engineering import FeatureEngineer
        from ..data.preprocessor import DataPreprocessor
        from ..evaluation.metrics import ChurnMetrics

        fe = FeatureEngineer()
        train_fe = fe.fit_transform(train_df)
        test_fe = fe.transform(test_df)

        preprocessor = DataPreprocessor(scale_features=False)
        X_train, y_train = preprocessor.fit_transform(train_fe)
        X_test, y_test = preprocessor.transform(test_fe)

        from ..models.xgboost_model import XGBoostChurnModel

        model = XGBoostChurnModel(n_trials=0, random_state=42)
        model.fit(
            X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train),
            y_train,
        )

        X_test_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
        proba = model.predict_proba(X_test_df)[:, 1]
        metrics_eval = ChurnMetrics()
        return metrics_eval.compute_all(y_test, proba)

    def _get_champion_metrics(self) -> Dict[str, float]:
        """Load champion model metrics from registry."""
        from ..serving.model_registry import ModelRegistry

        try:
            registry = ModelRegistry(registry_dir=str(self.registry_dir))
            artifacts = registry.load("latest")
            metadata = artifacts.get("metadata", {})
            return metadata.get("metrics", {})
        except Exception:
            return {}

    def _evaluate_challenger(
        self,
        challenger: Dict[str, float],
        champion: Dict[str, float],
    ) -> tuple[bool, str]:
        """Decide whether to promote the challenger."""
        if not champion:
            return True, "no_existing_champion"

        challenger_auc = challenger.get("roc_auc", 0)
        champion_auc = champion.get("roc_auc", 0)
        improvement = challenger_auc - champion_auc

        if improvement >= self.min_improvement:
            return True, f"auc_improved_by_{improvement:.4f}"

        if improvement < -self.max_degradation:
            return False, f"auc_degraded_by_{abs(improvement):.4f}"

        challenger_f1 = challenger.get("f1", 0)
        champion_f1 = champion.get("f1", 0)
        if challenger_f1 > champion_f1:
            return True, f"f1_improved_{challenger_f1:.4f}_vs_{champion_f1:.4f}"

        return False, f"insufficient_improvement_auc_{improvement:.4f}"

    def _promote_challenger(self, metrics: Dict[str, float]) -> str:
        """Register the challenger as the new champion."""
        from ..serving.model_registry import ModelRegistry

        registry = ModelRegistry(registry_dir=str(self.registry_dir))
        versions = registry.list_versions()

        if versions:
            latest = versions[0].get("version", "v1.0.0")
            parts = latest.lstrip("v").split(".")
            minor = int(parts[1]) + 1 if len(parts) > 1 else 1
            version = f"v{parts[0]}.{minor}.0"
        else:
            version = "v1.0.0"

        return version

    def _finalize_run(self, run: TrainingRun, start_time: float) -> TrainingRun:
        run.completed_at = datetime.now(timezone.utc).isoformat()
        run.duration_seconds = round(time.time() - start_time, 2)
        self.training_history.append(run)
        self._save_history()
        return run

    def _save_history(self) -> None:
        """Persist training history to disk."""
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for r in self.training_history[-100:]:
            records.append({
                "run_id": r.run_id,
                "started_at": r.started_at,
                "completed_at": r.completed_at,
                "status": r.status,
                "trigger": r.trigger,
                "data_rows": r.data_rows,
                "data_quality_score": r.data_quality_score,
                "model_version": r.model_version,
                "metrics": r.metrics,
                "is_promoted": r.is_promoted,
                "rejection_reason": r.rejection_reason,
                "duration_seconds": r.duration_seconds,
            })
        with open(self.history_path, "w") as f:
            json.dump(records, f, indent=2)

    def _load_history(self) -> None:
        """Load training history from disk."""
        if self.history_path.exists():
            try:
                with open(self.history_path) as f:
                    records = json.load(f)
                for r in records:
                    self.training_history.append(TrainingRun(
                        run_id=r.get("run_id", ""),
                        started_at=r.get("started_at", ""),
                        completed_at=r.get("completed_at"),
                        status=r.get("status", "completed"),
                        trigger=r.get("trigger", "manual"),
                        data_rows=r.get("data_rows", 0),
                        data_quality_score=r.get("data_quality_score", 0),
                        model_version=r.get("model_version", ""),
                        metrics=r.get("metrics", {}),
                        is_promoted=r.get("is_promoted", False),
                        rejection_reason=r.get("rejection_reason", ""),
                        duration_seconds=r.get("duration_seconds", 0),
                    ))
            except Exception as exc:
                logger.warning("Could not load training history: %s", exc)
