"""
Model Explainability Module
============================
Computes SHAP (SHapley Additive exPlanations) values for churn model
predictions and generates feature importance visualisations.

Supports TreeExplainer (XGBoost / RF) and KernelExplainer fallback for
arbitrary models.  All plots are saved to the reports/plots/ directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


class ShapExplainer:
    """
    Compute and visualise SHAP values for a trained churn model.

    Parameters
    ----------
    model : fitted sklearn-compatible model
        Must expose a ``predict_proba`` method.
    feature_names : list of str
        Names for the feature columns.
    output_dir : str or Path
        Directory where plots are saved.
    """

    def __init__(
        self,
        model,
        feature_names: List[str],
        output_dir: str | Path = "reports/plots/",
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._explainer: Optional[shap.Explainer] = None
        self._shap_values: Optional[np.ndarray] = None
        self._X_background: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Explainer creation
    # ------------------------------------------------------------------

    def build_explainer(
        self,
        X_background: pd.DataFrame | np.ndarray,
        max_background_samples: int = 500,
    ) -> "ShapExplainer":
        """
        Build a SHAP explainer appropriate for the model type.

        Uses TreeExplainer for XGBoost/RF (fast); falls back to
        KernelExplainer (model-agnostic but slower) for other models.

        Parameters
        ----------
        X_background : DataFrame or ndarray
            Background dataset for KernelExplainer (unused for TreeExplainer).
        max_background_samples : int
            Maximum samples to use as background for KernelExplainer.
        """
        X_arr = X_background.values if hasattr(X_background, "values") else X_background

        # Try TreeExplainer first (fast, exact)
        try:
            underlying = self._extract_underlying_model(self.model)
            self._explainer = shap.TreeExplainer(underlying)
            logger.info("Using SHAP TreeExplainer")
        except Exception:
            # Fall back to KernelExplainer
            idx = np.random.choice(
                len(X_arr), min(max_background_samples, len(X_arr)), replace=False
            )
            background = X_arr[idx]
            self._explainer = shap.KernelExplainer(
                lambda x: self.model.predict_proba(x)[:, 1], background
            )
            logger.info("Using SHAP KernelExplainer (slower)")

        self._X_background = X_arr
        return self

    def compute_shap_values(
        self,
        X: pd.DataFrame | np.ndarray,
        max_samples: int = 2000,
    ) -> np.ndarray:
        """
        Compute SHAP values for a dataset.

        Parameters
        ----------
        X : Features to explain.
        max_samples : int
            Maximum rows to compute SHAP values for (for speed).

        Returns
        -------
        np.ndarray of shape [n_samples, n_features].
        """
        if self._explainer is None:
            raise RuntimeError("Call build_explainer() first.")

        X_arr = X.values if hasattr(X, "values") else X
        if len(X_arr) > max_samples:
            idx = np.random.choice(len(X_arr), max_samples, replace=False)
            X_arr = X_arr[idx]

        logger.info("Computing SHAP values for %d samples...", len(X_arr))
        raw = self._explainer.shap_values(X_arr)

        # TreeExplainer returns [neg_class, pos_class] for binary classification
        if isinstance(raw, list):
            self._shap_values = raw[1]
        else:
            self._shap_values = raw

        return self._shap_values

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_summary(
        self,
        X: pd.DataFrame | np.ndarray,
        filename: str = "shap_summary.png",
        max_display: int = 20,
    ) -> Path:
        """
        Generate and save a SHAP beeswarm summary plot.

        Returns
        -------
        Path to the saved plot.
        """
        if self._shap_values is None:
            self.compute_shap_values(X)

        X_arr = X.values if hasattr(X, "values") else X
        n = len(self._shap_values)
        X_plot = X_arr[:n]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            self._shap_values,
            X_plot,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        out_path = self.output_dir / filename
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("SHAP summary plot saved: %s", out_path)
        return out_path

    def plot_bar_importance(
        self,
        filename: str = "shap_bar_importance.png",
        max_display: int = 20,
    ) -> Path:
        """
        Generate and save a SHAP mean absolute bar chart.
        """
        if self._shap_values is None:
            raise RuntimeError("Call compute_shap_values() first.")

        mean_abs = np.abs(self._shap_values).mean(axis=0)
        importance_df = pd.DataFrame(
            {"feature": self.feature_names, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=True).tail(max_display)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(importance_df["feature"], importance_df["mean_abs_shap"], color="#e74c3c")
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Feature Importance (SHAP)", fontsize=14)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("SHAP bar importance plot saved: %s", out_path)
        return out_path

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        filename: str = "shap_waterfall.png",
    ) -> Path:
        """Generate waterfall plot for a single prediction explanation."""
        if self._shap_values is None:
            raise RuntimeError("Call compute_shap_values() first.")

        fig, ax = plt.subplots(figsize=(10, 6))
        vals = self._shap_values[sample_idx]
        sorted_idx = np.argsort(np.abs(vals))[-15:]
        top_vals = vals[sorted_idx]
        top_names = [self.feature_names[i] for i in sorted_idx]

        colors = ["#e74c3c" if v > 0 else "#3498db" for v in top_vals]
        ax.barh(top_names, top_vals, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value (impact on churn probability)")
        ax.set_title(f"Prediction Explanation — Sample {sample_idx}", fontsize=13)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path

    # ------------------------------------------------------------------
    # Tabular output
    # ------------------------------------------------------------------

    def get_feature_importance_table(self) -> pd.DataFrame:
        """
        Return a sorted DataFrame of SHAP-based feature importances.

        Returns
        -------
        pd.DataFrame with columns ['feature', 'mean_abs_shap', 'rank'].
        """
        if self._shap_values is None:
            raise RuntimeError("Call compute_shap_values() first.")
        mean_abs = np.abs(self._shap_values).mean(axis=0)
        df = pd.DataFrame(
            {"feature": self.feature_names, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_underlying_model(model):
        """
        Extract the underlying sklearn/XGBoost model from wrappers.
        """
        # Handle our custom wrapper classes
        if hasattr(model, "model_"):
            return model.model_
        # Handle CalibratedClassifierCV
        if hasattr(model, "base_estimator"):
            return model.base_estimator
        return model
