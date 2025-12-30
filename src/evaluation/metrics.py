"""
Churn Evaluation Metrics
=========================
Comprehensive evaluation metrics for binary churn classification:
  - AUC-ROC, PR-AUC, F1, precision, recall
  - Brier score, log loss
  - Calibration curve
  - Confusion matrix utilities
  - Threshold optimisation (F1-optimal)

All plots are saved to the reports/plots/ directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


class ChurnMetrics:
    """
    Compute and visualise evaluation metrics for churn models.

    Parameters
    ----------
    output_dir : str or Path
        Directory where plots are saved.
    """

    def __init__(self, output_dir: str | Path = "reports/plots/") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Core metrics
    # ------------------------------------------------------------------

    def compute_all(
        self,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """
        Compute all standard churn evaluation metrics.

        Parameters
        ----------
        y_true : Ground-truth binary labels.
        y_proba : Predicted positive-class probabilities.
        threshold : float
            Decision threshold for binary predictions.

        Returns
        -------
        dict of metric_name → float value.
        """
        y_true = np.asarray(y_true)
        y_pred = (y_proba >= threshold).astype(int)

        metrics: Dict[str, float] = {
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "pr_auc": float(average_precision_score(y_true, y_proba)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "brier_score": float(brier_score_loss(y_true, y_proba)),
            "log_loss": float(log_loss(y_true, y_proba)),
            "threshold": threshold,
        }
        return metrics

    def find_optimal_threshold(
        self,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        metric: str = "f1",
    ) -> Tuple[float, float]:
        """
        Find the decision threshold that maximises the given metric.

        Parameters
        ----------
        metric : str
            'f1', 'precision', or 'recall'.

        Returns
        -------
        (optimal_threshold, best_metric_value)
        """
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_thresh, best_val = 0.5, 0.0

        for t in thresholds:
            y_pred = (y_proba >= t).astype(int)
            if metric == "f1":
                val = f1_score(y_true, y_pred, zero_division=0)
            elif metric == "precision":
                val = precision_score(y_true, y_pred, zero_division=0)
            elif metric == "recall":
                val = recall_score(y_true, y_pred, zero_division=0)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            if val > best_val:
                best_val = val
                best_thresh = t

        logger.info(
            "Optimal threshold for %s: %.2f (score=%.4f)",
            metric, best_thresh, best_val,
        )
        return best_thresh, best_val

    def compute_confusion_matrix(
        self,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Return confusion matrix at the given threshold."""
        y_pred = (np.asarray(y_proba) >= threshold).astype(int)
        return confusion_matrix(y_true, y_pred)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_roc_curve(
        self,
        model_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
        filename: str = "roc_curves.png",
    ) -> Path:
        """
        Plot ROC curves for multiple models on one figure.

        Parameters
        ----------
        model_results : dict
            Mapping model_name → (y_true, y_proba).

        Returns
        -------
        Path to the saved plot.
        """
        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

        for (name, (y_true, y_proba)), color in zip(model_results.items(), colors):
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auc = roc_auc_score(y_true, y_proba)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", color=color, lw=2)

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves — Churn Prediction", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("ROC curve saved: %s", out_path)
        return out_path

    def plot_precision_recall(
        self,
        model_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
        filename: str = "pr_curves.png",
    ) -> Path:
        """Plot Precision-Recall curves for multiple models."""
        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

        for (name, (y_true, y_proba)), color in zip(model_results.items(), colors):
            prec, rec, _ = precision_recall_curve(y_true, y_proba)
            ap = average_precision_score(y_true, y_proba)
            ax.plot(rec, prec, label=f"{name} (AP={ap:.4f})", color=color, lw=2)

        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curves — Churn Prediction", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path

    def plot_calibration_curve(
        self,
        model_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
        n_bins: int = 10,
        filename: str = "calibration_curve.png",
    ) -> Path:
        """Plot calibration curves (reliability diagrams) for multiple models."""
        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")

        for (name, (y_true, y_proba)), color in zip(model_results.items(), colors):
            fraction_pos, mean_pred = calibration_curve(
                y_true, y_proba, n_bins=n_bins, strategy="quantile"
            )
            ax.plot(mean_pred, fraction_pos, marker="o", label=name, color=color, lw=2)

        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title("Calibration Curve", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path

    def plot_score_distribution(
        self,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        filename: str = "score_distribution.png",
    ) -> Path:
        """Plot churn probability distributions for churn vs. non-churn."""
        fig, ax = plt.subplots(figsize=(9, 5))
        y_true = np.asarray(y_true)

        ax.hist(
            y_proba[y_true == 0], bins=50, alpha=0.6,
            label="Non-churn", color="#3498db", density=True
        )
        ax.hist(
            y_proba[y_true == 1], bins=50, alpha=0.6,
            label="Churn", color="#e74c3c", density=True
        )
        ax.set_xlabel("Predicted Churn Probability", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Score Distribution by True Label", fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path
