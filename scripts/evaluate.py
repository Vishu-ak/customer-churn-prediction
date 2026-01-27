"""
Model Evaluation CLI Script
=============================
Evaluates a registered model on a held-out dataset and generates
a full evaluation report including metrics, plots, and SHAP analysis.

Usage:
  # Evaluate latest model on default test data:
  python scripts/evaluate.py

  # Evaluate a specific version:
  python scripts/evaluate.py --model-version v1.2.0

  # Evaluate on a custom dataset:
  python scripts/evaluate.py --data data/raw/customers_q4.csv

  # Run drift detection against training reference data:
  python scripts/evaluate.py --detect-drift --reference data/processed/features.parquet
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoader
from src.data.feature_engineering import FeatureEngineer
from src.data.preprocessor import DataPreprocessor
from src.evaluation.metrics import ChurnMetrics
from src.evaluation.drift_detector import DriftDetector
from src.evaluation.reporter import EvaluationReporter
from src.serving.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate customer churn prediction models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to evaluation data (defaults to config raw_data path)"
    )
    parser.add_argument(
        "--model-version", type=str, default="latest",
        help="Model registry version to evaluate"
    )
    parser.add_argument(
        "--registry-dir", type=str, default="models/registry/",
        help="Model registry directory"
    )
    parser.add_argument(
        "--output-dir", type=str, default="reports/",
        help="Directory for evaluation reports and plots"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Decision threshold for binary classification"
    )
    parser.add_argument(
        "--detect-drift", action="store_true",
        help="Run drift detection"
    )
    parser.add_argument(
        "--reference", type=str, default=None,
        help="Reference dataset path for drift detection"
    )
    parser.add_argument(
        "--compute-shap", action="store_true",
        help="Compute and plot SHAP values (slow for large datasets)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # ------------------------------------------------------------------
    # 1. Load model from registry
    # ------------------------------------------------------------------
    logger.info("Loading model version '%s' from registry...", args.model_version)
    registry = ModelRegistry(registry_dir=args.registry_dir)
    artifacts = registry.load(args.model_version)
    model = artifacts["model"]
    preprocessor: DataPreprocessor = artifacts.get("preprocessor")
    feature_engineer: FeatureEngineer = artifacts.get("feature_engineer")
    resolved_version = artifacts["version"]
    logger.info("Loaded model version: %s", resolved_version)

    # ------------------------------------------------------------------
    # 2. Load evaluation data
    # ------------------------------------------------------------------
    data_path = args.data or config["paths"]["raw_data"]
    loader = DataLoader(args.config)
    df = loader.load(data_path)

    # Use test split
    _, _, test_df = loader.split(
        df,
        test_size=config["splits"]["test_size"],
        val_size=config["splits"]["val_size"],
        random_state=config["project"]["random_seed"],
    )
    logger.info("Evaluating on %d test samples", len(test_df))

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    if feature_engineer is not None:
        test_df = feature_engineer.transform(test_df)
    else:
        fe = FeatureEngineer()
        test_df = fe.fit_transform(test_df)

    # ------------------------------------------------------------------
    # 4. Preprocessing
    # ------------------------------------------------------------------
    target_col = config["features"]["target"]
    y_test = test_df[target_col].values

    if preprocessor is not None:
        X_test, _ = preprocessor.transform(test_df)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test, columns=preprocessor.get_feature_names())
    else:
        X_test = test_df.drop(columns=[target_col, "customer_id"], errors="ignore")

    # ------------------------------------------------------------------
    # 5. Compute predictions and metrics
    # ------------------------------------------------------------------
    y_proba = model.predict_proba(X_test)[:, 1]

    evaluator = ChurnMetrics(output_dir=args.output_dir + "/plots/")
    metrics = evaluator.compute_all(y_test, y_proba, threshold=args.threshold)

    logger.info("=" * 50)
    logger.info("Evaluation Results (version %s)", resolved_version)
    logger.info("=" * 50)
    for metric, value in metrics.items():
        logger.info("  %-18s %.4f", metric, value)
    logger.info("=" * 50)

    # ------------------------------------------------------------------
    # 6. Find optimal threshold
    # ------------------------------------------------------------------
    opt_thresh, opt_f1 = evaluator.find_optimal_threshold(y_test, y_proba, metric="f1")
    logger.info("Optimal F1 threshold: %.2f → F1=%.4f", opt_thresh, opt_f1)

    # ------------------------------------------------------------------
    # 7. Generate plots
    # ------------------------------------------------------------------
    plot_paths = []
    model_results = {resolved_version: (y_test, y_proba)}

    p = evaluator.plot_roc_curve(model_results)
    plot_paths.append(p)
    p = evaluator.plot_precision_recall(model_results)
    plot_paths.append(p)
    p = evaluator.plot_calibration_curve(model_results)
    plot_paths.append(p)
    p = evaluator.plot_score_distribution(y_test, y_proba)
    plot_paths.append(p)

    # ------------------------------------------------------------------
    # 8. SHAP analysis (optional)
    # ------------------------------------------------------------------
    shap_importance = None
    if args.compute_shap:
        from src.models.explainability import ShapExplainer
        feature_names = (
            list(X_test.columns) if hasattr(X_test, "columns")
            else [f"f{i}" for i in range(X_test.shape[1])]
        )
        explainer = ShapExplainer(
            model=model,
            feature_names=feature_names,
            output_dir=args.output_dir + "/plots/",
        )
        explainer.build_explainer(X_test)
        explainer.compute_shap_values(X_test)
        p = explainer.plot_summary(X_test)
        plot_paths.append(p)
        p = explainer.plot_bar_importance()
        plot_paths.append(p)
        shap_importance = explainer.get_feature_importance_table()

    # ------------------------------------------------------------------
    # 9. Drift detection (optional)
    # ------------------------------------------------------------------
    drift_results = None
    if args.detect_drift and args.reference:
        logger.info("Running drift detection against %s", args.reference)
        ref_df = loader.load(args.reference)
        drift_detector = DriftDetector(
            features_to_monitor=config["drift"]["features_to_monitor"]
        )
        drift_detector.fit(ref_df)
        drift_results = drift_detector.detect(test_df)
        logger.info(
            "Drift status: %s (max PSI=%.4f)",
            drift_results["status"],
            drift_results["max_psi"],
        )

    # ------------------------------------------------------------------
    # 10. Save reports
    # ------------------------------------------------------------------
    reporter = EvaluationReporter(output_dir=args.output_dir)
    reporter.save_json_report(
        metrics={resolved_version: metrics},
        feature_importance=shap_importance,
        drift_results=drift_results,
        extra_metadata={
            "model_version": resolved_version,
            "n_samples_evaluated": len(y_test),
            "churn_rate": float(y_test.mean()),
            "threshold": args.threshold,
            "optimal_f1_threshold": float(opt_thresh),
        },
    )
    reporter.save_html_report(
        metrics={resolved_version: metrics},
        plot_paths=plot_paths,
        feature_importance=shap_importance,
    )

    logger.info("Evaluation complete. Reports saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
