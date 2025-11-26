"""
Data Loader Module
==================
Handles reading, validating, and splitting customer churn data.

Supports CSV, Parquet, and JSON input formats with comprehensive
schema validation and data quality checks.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: List[str] = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "churned",
]

NUMERIC_COLUMNS: List[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_last_3m",
    "support_tickets_total",
    "login_frequency_30d",
    "login_frequency_90d",
    "feature_adoption_rate",
    "num_products_used",
    "avg_session_duration_min",
    "days_since_last_login",
    "days_since_last_support",
    "nps_score",
    "contract_renewal_days_remaining",
    "overage_charges_3m",
    "failed_payments_3m",
    "active_users_count",
    "seats_used",
    "seats_total",
]

CATEGORICAL_COLUMNS: List[str] = [
    "contract_type",
    "payment_method",
    "plan_tier",
    "industry",
    "company_size",
    "acquisition_channel",
]

VALUE_RANGES: Dict[str, Tuple[float, float]] = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 50_000),
    "total_charges": (0, 5_000_000),
    "feature_adoption_rate": (0.0, 1.0),
    "nps_score": (0, 10),
    "seats_used": (0, 100_000),
    "seats_total": (1, 100_000),
}


class DataValidationError(Exception):
    """Raised when data fails schema or quality checks."""


class DataLoader:
    """
    Loads and validates customer churn data from various file formats.

    Parameters
    ----------
    config_path : str or Path, optional
        Path to the YAML configuration file.
    """

    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        self.config: Dict = {}
        if config_path is not None:
            self.config = self._load_config(config_path)
        self._validation_report: Dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: str | Path, **kwargs) -> pd.DataFrame:
        """
        Load data from a file path. Detects format from extension.

        Parameters
        ----------
        path : str or Path
            Path to input data file (.csv, .parquet, .json).
        **kwargs
            Passed directly to the underlying pandas reader.

        Returns
        -------
        pd.DataFrame
            Loaded and validated DataFrame.

        Raises
        ------
        FileNotFoundError
            If the path does not exist.
        DataValidationError
            If the data fails schema checks.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info("Loading data from %s", path)
        readers = {
            ".csv": pd.read_csv,
            ".parquet": pd.read_parquet,
            ".json": pd.read_json,
        }
        reader = readers.get(path.suffix.lower())
        if reader is None:
            raise ValueError(f"Unsupported file format: {path.suffix}")

        df = reader(path, **kwargs)
        logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))

        self._validate(df)
        return df

    def split(
        self,
        df: pd.DataFrame,
        target_col: str = "churned",
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Stratified train / validation / test split.

        Parameters
        ----------
        df : pd.DataFrame
        target_col : str
        test_size : float
            Fraction of total data for the test set.
        val_size : float
            Fraction of total data for the validation set.
        random_state : int

        Returns
        -------
        (train_df, val_df, test_df)
        """
        y = df[target_col]

        # First split off test set
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, stratify=y, random_state=random_state
        )

        # Split remaining into train + val
        val_fraction_of_train_val = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_fraction_of_train_val,
            stratify=train_val_df[target_col],
            random_state=random_state,
        )

        logger.info(
            "Split: train=%d, val=%d, test=%d",
            len(train_df), len(val_df), len(test_df),
        )
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            churn_rate = split_df[target_col].mean()
            logger.info("  %s churn rate: %.3f", split_name, churn_rate)

        return train_df, val_df, test_df

    def get_validation_report(self) -> Dict:
        """Return the most recent validation report."""
        return self._validation_report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate(self, df: pd.DataFrame) -> None:
        """Run all validation checks and raise on critical failures."""
        report: Dict = {"errors": [], "warnings": []}

        # 1. Required columns
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")

        # 2. Null rate per column
        null_rates = df.isnull().mean()
        high_null = null_rates[null_rates > 0.3]
        if not high_null.empty:
            report["warnings"].append(
                f"Columns with >30% nulls: {high_null.to_dict()}"
            )

        # 3. Value ranges
        for col, (lo, hi) in VALUE_RANGES.items():
            if col in df.columns:
                out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
                if out_of_range > 0:
                    frac = out_of_range / len(df)
                    msg = f"{col}: {out_of_range} out-of-range values ({frac:.2%})"
                    if frac > 0.05:
                        report["errors"].append(msg)
                    else:
                        report["warnings"].append(msg)

        # 4. Duplicate customer_id
        if "customer_id" in df.columns:
            n_dupes = df["customer_id"].duplicated().sum()
            if n_dupes > 0:
                report["warnings"].append(f"{n_dupes} duplicate customer_ids")

        # 5. Target distribution
        if "churned" in df.columns:
            churn_rate = df["churned"].mean()
            logger.info("Overall churn rate: %.3f", churn_rate)
            if not (0.01 <= churn_rate <= 0.60):
                report["warnings"].append(
                    f"Unusual churn rate: {churn_rate:.3f}"
                )

        self._validation_report = report

        if report["errors"]:
            raise DataValidationError(
                "Data validation failed:\n" + "\n".join(report["errors"])
            )
        if report["warnings"]:
            for w in report["warnings"]:
                logger.warning("Data warning: %s", w)

    @staticmethod
    def _load_config(path: str | Path) -> Dict:
        with open(path) as f:
            return yaml.safe_load(f)
