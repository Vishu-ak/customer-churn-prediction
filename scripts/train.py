"""
Training CLI Script
====================
Command-line interface for training the customer churn prediction pipeline.

Orchestrates data loading, feature engineering, preprocessing, model training
(XGBoost with Optuna + RF + stacking ensemble), evaluation, and model registration.

Usage:
  # Full pipeline with Optuna tuning:
  python scripts/train.py

  # Skip tuning for a fast run:
  python scripts/train.py --no-tune

  # Train on specific data file:
  python scripts/train.py --data data/raw/customers.csv

  # Register as a specific version:
  python scripts/train.py --version v1.2.0
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import ModelTrainer
from src.serving.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / "logs" / "train.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train customer churn prediction models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Override data path from config"
    )
    parser.add_argument(
        "--output-dir", type=str, default="models/registry/",
        help="Directory for model artifacts"
    )
    parser.add_argument(
        "--version", type=str, default="v1.0.0",
        help="Model version to register (e.g. v1.0.0)"
    )
    parser.add_argument(
        "--no-tune", action="store_true",
        help="Skip Optuna tuning (use default XGBoost params)"
    )
    parser.add_argument(
        "--no-ensemble", action="store_true",
        help="Skip stacking ensemble training"
    )
    parser.add_argument(
        "--generate-data", action="store_true",
        help="Generate synthetic data before training"
    )
    parser.add_argument(
        "--n-trials", type=int, default=None,
        help="Override number of Optuna trials from config"
    )
    return parser.parse_args()


def ensure_log_dir() -> None:
    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)


def maybe_generate_data(config_path: str) -> None:
    """Generate synthetic data if raw data file does not exist."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    data_path = Path(config["paths"]["raw_data"])
    if not data_path.exists():
        logger.info("Raw data not found. Generating synthetic dataset...")
        from scripts.generate_synthetic_data import generate_data
        df = generate_data(
            n_samples=config["data_generation"]["n_samples"],
            random_seed=config["project"]["random_seed"],
        )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
        logger.info("Synthetic data saved to %s", data_path)
    else:
        logger.info("Using existing data at %s", data_path)


def main() -> None:
    ensure_log_dir()
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Customer Churn Prediction — Training Pipeline")
    logger.info("=" * 60)
    logger.info("Config:   %s", args.config)
    logger.info("Version:  %s", args.version)
    logger.info("Tuning:   %s", not args.no_tune)
    logger.info("Ensemble: %s", not args.no_ensemble)

    # Optionally generate data
    if args.generate_data:
        maybe_generate_data(args.config)
    else:
        # Auto-generate if data is missing
        with open(args.config) as f:
            config = yaml.safe_load(f)
        if not Path(config["paths"]["raw_data"]).exists():
            logger.info("No data found — auto-generating synthetic dataset...")
            maybe_generate_data(args.config)

    # Override n_trials if specified
    if args.n_trials is not None:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        config["xgboost"]["optuna_trials"] = args.n_trials
        import tempfile, os
        tmpfile = tempfile.mktemp(suffix=".yaml")
        with open(tmpfile, "w") as f:
            yaml.dump(config, f)
        args.config = tmpfile

    # Run training pipeline
    trainer = ModelTrainer(
        config_path=args.config,
        output_dir=args.output_dir,
    )

    results = trainer.run(
        data_path=args.data,
        tune_xgb=not args.no_tune,
        train_ensemble=not args.no_ensemble,
    )

    # Print results table
    trainer.print_results_table()

    # Register best model
    registry = ModelRegistry(registry_dir=args.output_dir)
    import pickle
    model_path = Path(args.output_dir) / "ensemble_model.pkl"
    if not model_path.exists():
        model_path = Path(args.output_dir) / "xgboost_model.pkl"

    if model_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        preprocessor_path = Path(args.output_dir) / "preprocessor.pkl"
        preprocessor = None
        if preprocessor_path.exists():
            with open(preprocessor_path, "rb") as f:
                preprocessor = pickle.load(f)

        fe_path = Path(args.output_dir) / "feature_engineer.pkl"
        feature_engineer = None
        if fe_path.exists():
            with open(fe_path, "rb") as f:
                feature_engineer = pickle.load(f)

        registry.register(
            version=args.version,
            model=model,
            preprocessor=preprocessor,
            feature_engineer=feature_engineer,
            metrics=results.get("ensemble", results.get("xgboost", {})),
            params={},
        )
        logger.info("Model registered as version %s", args.version)

    logger.info("Training pipeline complete.")
    logger.info(
        "Best model: Ensemble AUC-ROC=%.4f",
        results.get("ensemble", results.get("xgboost", {})).get("roc_auc", 0),
    )


if __name__ == "__main__":
    main()
