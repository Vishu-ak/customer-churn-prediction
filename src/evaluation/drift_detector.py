"""
Model Drift Detection
======================
Detects data and prediction drift using the Population Stability Index (PSI).

PSI measures how much a feature distribution has shifted between a reference
period (training data) and a current deployment window.

PSI interpretation:
  < 0.1  → No significant change
  0.1–0.2 → Moderate shift — monitor closely
  > 0.2  → Significant shift — retrain or investigate

Also supports:
  - Prediction score drift detection
  - Kolmogorov-Smirnov two-sample tests
  - Summary reporting
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

PSI_WARNING = 0.1
PSI_CRITICAL = 0.2


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute Population Stability Index between two numeric distributions.

    PSI = Σ (p_current - p_reference) * ln(p_current / p_reference)

    Parameters
    ----------
    reference : np.ndarray
        Distribution from training/reference period.
    current : np.ndarray
        Distribution from current/deployment period.
    n_bins : int
        Number of equal-width bins.
    epsilon : float
        Small constant to avoid log(0).

    Returns
    -------
    float PSI value.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)

    # Define bin edges from reference distribution
    min_val = min(ref.min(), cur.min())
    max_val = max(ref.max(), cur.max())
    bins = np.linspace(min_val, max_val, n_bins + 1)
    bins[0] -= 1e-6
    bins[-1] += 1e-6

    ref_counts, _ = np.histogram(ref, bins=bins)
    cur_counts, _ = np.histogram(cur, bins=bins)

    ref_pct = (ref_counts / len(ref)) + epsilon
    cur_pct = (cur_counts / len(cur)) + epsilon

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


class DriftDetector:
    """
    Monitors feature and prediction drift over time using PSI and KS tests.

    Usage:
      1. Call :meth:`fit` with training data to set the reference distributions.
      2. At regular intervals call :meth:`detect` with current production data.

    Parameters
    ----------
    n_bins : int
        PSI bin count.
    psi_warning : float
        PSI threshold for warning status.
    psi_critical : float
        PSI threshold for critical alert.
    features_to_monitor : list of str, optional
        Subset of feature names to monitor. Defaults to all numeric columns.
    """

    def __init__(
        self,
        n_bins: int = 10,
        psi_warning: float = PSI_WARNING,
        psi_critical: float = PSI_CRITICAL,
        features_to_monitor: Optional[List[str]] = None,
    ) -> None:
        self.n_bins = n_bins
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.features_to_monitor = features_to_monitor

        self._reference_data: Optional[pd.DataFrame] = None
        self._reference_scores: Optional[np.ndarray] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Fitting (sets reference distributions)
    # ------------------------------------------------------------------

    def fit(
        self,
        reference_df: pd.DataFrame,
        reference_scores: Optional[np.ndarray] = None,
    ) -> "DriftDetector":
        """
        Store reference distributions from training data.

        Parameters
        ----------
        reference_df : pd.DataFrame
            Training feature set.
        reference_scores : np.ndarray, optional
            Training set prediction probabilities.

        Returns
        -------
        self
        """
        self._reference_data = reference_df.select_dtypes(include=[np.number]).copy()
        self._reference_scores = reference_scores

        if self.features_to_monitor:
            self._reference_data = self._reference_data[
                [f for f in self.features_to_monitor if f in self._reference_data.columns]
            ]

        self._is_fitted = True
        logger.info(
            "DriftDetector fitted on %d rows, %d features",
            len(reference_df),
            len(self._reference_data.columns),
        )
        return self

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        current_df: pd.DataFrame,
        current_scores: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict]:
        """
        Compute PSI and KS statistics for all monitored features.

        Parameters
        ----------
        current_df : pd.DataFrame
            Current production feature data.
        current_scores : np.ndarray, optional
            Current prediction probabilities.

        Returns
        -------
        dict with keys:
          'feature_psi': {feature_name: psi_value}
          'feature_ks': {feature_name: {'statistic': ..., 'pvalue': ...}}
          'score_psi': float (if scores provided)
          'alerts': list of alert strings
          'status': 'ok' | 'warning' | 'critical'
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before detect().")

        current_numeric = current_df.select_dtypes(include=[np.number])
        feature_psi: Dict[str, float] = {}
        feature_ks: Dict[str, Dict] = {}
        alerts: List[str] = []

        for col in self._reference_data.columns:
            if col not in current_numeric.columns:
                continue

            ref_vals = self._reference_data[col].dropna().values
            cur_vals = current_numeric[col].dropna().values

            # PSI
            psi = compute_psi(ref_vals, cur_vals, n_bins=self.n_bins)
            feature_psi[col] = psi

            if psi > self.psi_critical:
                alerts.append(f"CRITICAL drift in '{col}' (PSI={psi:.3f})")
            elif psi > self.psi_warning:
                alerts.append(f"WARNING drift in '{col}' (PSI={psi:.3f})")

            # KS test
            ks_stat, ks_pvalue = stats.ks_2samp(ref_vals, cur_vals)
            feature_ks[col] = {"statistic": float(ks_stat), "pvalue": float(ks_pvalue)}

        # Score drift
        score_psi = None
        if current_scores is not None and self._reference_scores is not None:
            score_psi = compute_psi(
                self._reference_scores, current_scores, n_bins=self.n_bins
            )
            if score_psi > self.psi_critical:
                alerts.append(f"CRITICAL score drift (PSI={score_psi:.3f})")
            elif score_psi > self.psi_warning:
                alerts.append(f"WARNING score drift (PSI={score_psi:.3f})")

        # Overall status
        max_psi = max(feature_psi.values()) if feature_psi else 0.0
        if score_psi:
            max_psi = max(max_psi, score_psi)

        if max_psi > self.psi_critical:
            status = "critical"
        elif max_psi > self.psi_warning:
            status = "warning"
        else:
            status = "ok"

        result = {
            "feature_psi": feature_psi,
            "feature_ks": feature_ks,
            "score_psi": score_psi,
            "alerts": alerts,
            "status": status,
            "max_psi": max_psi,
        }

        if alerts:
            for alert in alerts:
                logger.warning("DRIFT ALERT: %s", alert)
        else:
            logger.info("Drift check passed. Max PSI=%.4f", max_psi)

        return result

    def get_psi_summary(
        self, drift_results: Dict[str, Dict]
    ) -> pd.DataFrame:
        """
        Return a sorted DataFrame of PSI values with severity labels.

        Parameters
        ----------
        drift_results : dict
            Output from :meth:`detect`.

        Returns
        -------
        pd.DataFrame with columns ['feature', 'psi', 'severity'].
        """
        rows = []
        for feat, psi in drift_results["feature_psi"].items():
            if psi > self.psi_critical:
                severity = "CRITICAL"
            elif psi > self.psi_warning:
                severity = "WARNING"
            else:
                severity = "OK"
            rows.append({"feature": feat, "psi": psi, "severity": severity})

        return (
            pd.DataFrame(rows)
            .sort_values("psi", ascending=False)
            .reset_index(drop=True)
        )
