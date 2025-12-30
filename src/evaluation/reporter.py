"""
Evaluation Report Generator
============================
Generates comprehensive HTML and JSON evaluation reports combining
model metrics, SHAP importance, calibration curves, and drift results.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EvaluationReporter:
    """
    Generates structured evaluation reports from model results.

    Parameters
    ----------
    output_dir : str or Path
        Base directory for saving reports.
    """

    def __init__(self, output_dir: str | Path = "reports/") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # JSON report
    # ------------------------------------------------------------------

    def save_json_report(
        self,
        metrics: Dict[str, Dict[str, float]],
        feature_importance: Optional[pd.DataFrame] = None,
        drift_results: Optional[Dict] = None,
        extra_metadata: Optional[Dict] = None,
    ) -> Path:
        """
        Save a machine-readable JSON evaluation report.

        Parameters
        ----------
        metrics : dict
            Mapping model_name → metrics dict.
        feature_importance : pd.DataFrame, optional
            Columns ['feature', 'mean_abs_shap'].
        drift_results : dict, optional
            Output from DriftDetector.detect().
        extra_metadata : dict, optional
            Any additional key-value pairs to include.

        Returns
        -------
        Path to the saved report.
        """
        report = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "model_comparison": metrics,
        }

        if feature_importance is not None:
            report["feature_importance"] = (
                feature_importance.head(20).to_dict(orient="records")
            )

        if drift_results is not None:
            report["drift"] = {
                "status": drift_results.get("status"),
                "max_psi": drift_results.get("max_psi"),
                "alerts": drift_results.get("alerts", []),
                "top_drifted_features": sorted(
                    drift_results.get("feature_psi", {}).items(),
                    key=lambda x: x[1], reverse=True
                )[:10],
            }

        if extra_metadata:
            report["metadata"] = extra_metadata

        out_path = self.output_dir / "evaluation_report.json"
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2, default=self._json_serializer)

        logger.info("JSON report saved: %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # HTML report
    # ------------------------------------------------------------------

    def save_html_report(
        self,
        metrics: Dict[str, Dict[str, float]],
        plot_paths: Optional[List[str | Path]] = None,
        feature_importance: Optional[pd.DataFrame] = None,
    ) -> Path:
        """
        Generate a self-contained HTML evaluation report.

        Parameters
        ----------
        metrics : dict
        plot_paths : list of str or Path
            Paths to plot PNGs to embed in the report (base64 encoded).
        feature_importance : pd.DataFrame, optional

        Returns
        -------
        Path to the saved HTML report.
        """
        import base64

        plot_html = ""
        if plot_paths:
            for p in plot_paths:
                p = Path(p)
                if p.exists():
                    with open(p, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                    plot_html += (
                        f'<div class="plot-container">'
                        f'<h3>{p.stem.replace("_", " ").title()}</h3>'
                        f'<img src="data:image/png;base64,{b64}" '
                        f'style="max-width:100%;height:auto;">'
                        f'</div>\n'
                    )

        # Build metrics table HTML
        metrics_rows = ""
        for model_name, m in metrics.items():
            metrics_rows += (
                f"<tr>"
                f"<td><b>{model_name}</b></td>"
                f"<td>{m.get('roc_auc', 0):.4f}</td>"
                f"<td>{m.get('pr_auc', 0):.4f}</td>"
                f"<td>{m.get('f1', 0):.4f}</td>"
                f"<td>{m.get('precision', 0):.4f}</td>"
                f"<td>{m.get('recall', 0):.4f}</td>"
                f"<td>{m.get('brier_score', 0):.4f}</td>"
                f"</tr>\n"
            )

        # Feature importance table
        fi_table = ""
        if feature_importance is not None:
            fi_table = "<h2>Top 20 Features by SHAP Value</h2><table><tr><th>Rank</th><th>Feature</th><th>Mean |SHAP|</th></tr>"
            for _, row in feature_importance.head(20).iterrows():
                fi_table += f"<tr><td>{int(row.get('rank', 0))}</td><td>{row['feature']}</td><td>{row['mean_abs_shap']:.5f}</td></tr>"
            fi_table += "</table>"

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Churn Model Evaluation Report</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; max-width: 1200px; margin: 0 auto; padding: 24px; color: #222; }}
    h1 {{ color: #2c3e50; border-bottom: 3px solid #e74c3c; padding-bottom: 8px; }}
    h2 {{ color: #34495e; margin-top: 32px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
    th {{ background: #2c3e50; color: white; padding: 10px 14px; text-align: left; }}
    td {{ padding: 9px 14px; border-bottom: 1px solid #eee; }}
    tr:hover {{ background: #f8f9fa; }}
    .plot-container {{ margin: 24px 0; padding: 16px; background: #f8f9fa; border-radius: 8px; }}
    .generated {{ color: #888; font-size: 13px; margin-top: 48px; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; }}
    .badge-good {{ background: #d5f5e3; color: #1e8449; }}
    .badge-warn {{ background: #fef9e7; color: #b7950b; }}
  </style>
</head>
<body>
  <h1>Customer Churn Prediction — Evaluation Report</h1>
  <p>Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>

  <h2>Model Performance Comparison</h2>
  <table>
    <tr>
      <th>Model</th><th>AUC-ROC</th><th>PR-AUC</th>
      <th>F1</th><th>Precision</th><th>Recall</th><th>Brier Score</th>
    </tr>
    {metrics_rows}
  </table>

  {fi_table}

  <h2>Visualisations</h2>
  {plot_html}

  <p class="generated">Customer Churn Prediction v1.0.0 — Generated by EvaluationReporter</p>
</body>
</html>"""

        out_path = self.output_dir / "evaluation_report.html"
        with open(out_path, "w") as f:
            f.write(html)

        logger.info("HTML report saved: %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _json_serializer(obj: Any) -> Any:
        """Handle non-serialisable numpy/pandas types."""
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")
