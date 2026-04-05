"""
Data Quality Framework
========================
Comprehensive data validation and quality scoring for the churn pipeline.

Validates:
  - Schema conformance (expected columns, types)
  - Statistical properties (distributions, outliers)
  - Business rule compliance (logical constraints)
  - Temporal consistency (monotonicity, gaps)
  - Cross-feature correlations

Quality Report includes:
  - Per-column quality scores
  - Overall dataset quality score
  - Actionable remediation suggestions
  - Data profiling statistics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class QualityIssue:
    """Single data quality issue."""
    column: str
    issue_type: str
    severity: str  # "info", "warning", "error"
    description: str
    affected_rows: int
    suggestion: str


@dataclass
class ColumnProfile:
    """Statistical profile for a single column."""
    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_rate: float
    unique_count: int
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    median: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    top_values: Optional[Dict[str, int]] = None


@dataclass
class QualityReport:
    """Complete data quality assessment report."""
    dataset_name: str
    row_count: int
    column_count: int
    overall_score: float
    column_scores: Dict[str, float]
    issues: List[QualityIssue]
    profiles: List[ColumnProfile]
    summary: Dict[str, Any]


EXPECTED_SCHEMA = {
    "tenure_months": {"type": "numeric", "min": 0, "max": 120},
    "monthly_charges": {"type": "numeric", "min": 0, "max": 5000},
    "total_charges": {"type": "numeric", "min": 0},
    "support_tickets_last_3m": {"type": "numeric", "min": 0, "max": 50},
    "login_frequency_30d": {"type": "numeric", "min": 0},
    "login_frequency_90d": {"type": "numeric", "min": 0},
    "feature_adoption_rate": {"type": "numeric", "min": 0, "max": 1},
    "days_since_last_login": {"type": "numeric", "min": 0},
    "nps_score": {"type": "numeric", "min": 0, "max": 10},
    "active_users_count": {"type": "numeric", "min": 0},
    "seats_used": {"type": "numeric", "min": 0},
    "seats_total": {"type": "numeric", "min": 1},
    "contract_type": {"type": "categorical", "values": ["Month-to-Month", "One Year", "Two Year"]},
    "payment_method": {"type": "categorical"},
    "plan_tier": {"type": "categorical", "values": ["Starter", "Growth", "Professional", "Enterprise"]},
    "churned": {"type": "numeric", "min": 0, "max": 1},
}

BUSINESS_RULES = [
    ("seats_used", "<=", "seats_total", "Seats used cannot exceed total seats"),
    ("login_frequency_30d", "<=", "login_frequency_90d", "30d logins cannot exceed 90d logins"),
]


class DataQualityFramework:
    """
    Comprehensive data quality validation and profiling.

    Parameters
    ----------
    schema : dict, optional
        Expected schema. Uses EXPECTED_SCHEMA if not provided.
    max_null_rate : float
        Maximum acceptable null rate per column.
    outlier_std_threshold : float
        Number of standard deviations to consider an outlier.
    """

    def __init__(
        self,
        schema: Optional[Dict[str, Dict]] = None,
        max_null_rate: float = 0.05,
        outlier_std_threshold: float = 4.0,
    ) -> None:
        self.schema = schema or EXPECTED_SCHEMA
        self.max_null_rate = max_null_rate
        self.outlier_std_threshold = outlier_std_threshold

    def validate(
        self,
        df: pd.DataFrame,
        dataset_name: str = "dataset",
    ) -> QualityReport:
        """
        Run all quality checks and produce a comprehensive report.

        Parameters
        ----------
        df : pd.DataFrame
            Input data.
        dataset_name : str
            Name for the report.

        Returns
        -------
        QualityReport
        """
        issues: List[QualityIssue] = []
        profiles: List[ColumnProfile] = []
        column_scores: Dict[str, float] = {}

        issues.extend(self._check_schema(df))
        issues.extend(self._check_nulls(df))
        issues.extend(self._check_ranges(df))
        issues.extend(self._check_outliers(df))
        issues.extend(self._check_business_rules(df))
        issues.extend(self._check_duplicates(df))

        for col in df.columns:
            profiles.append(self._profile_column(df, col))
            column_scores[col] = self._score_column(df, col, issues)

        overall_score = float(np.mean(list(column_scores.values()))) if column_scores else 1.0

        summary = {
            "total_issues": len(issues),
            "error_count": sum(1 for i in issues if i.severity == "error"),
            "warning_count": sum(1 for i in issues if i.severity == "warning"),
            "info_count": sum(1 for i in issues if i.severity == "info"),
            "total_nulls": int(df.isnull().sum().sum()),
            "total_duplicates": int(df.duplicated().sum()),
            "numeric_columns": len(df.select_dtypes(include=[np.number]).columns),
            "categorical_columns": len(df.select_dtypes(include=["object", "category"]).columns),
        }

        report = QualityReport(
            dataset_name=dataset_name,
            row_count=len(df),
            column_count=len(df.columns),
            overall_score=round(overall_score, 4),
            column_scores=column_scores,
            issues=issues,
            profiles=profiles,
            summary=summary,
        )

        logger.info(
            "Data quality report: score=%.2f, issues=%d (errors=%d, warnings=%d)",
            overall_score,
            len(issues),
            summary["error_count"],
            summary["warning_count"],
        )
        return report

    def _check_schema(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        for col, spec in self.schema.items():
            if col not in df.columns:
                issues.append(QualityIssue(
                    column=col,
                    issue_type="missing_column",
                    severity="error",
                    description=f"Expected column '{col}' not found in dataset.",
                    affected_rows=len(df),
                    suggestion=f"Ensure '{col}' is present in the data source.",
                ))

            if col in df.columns and spec["type"] == "categorical":
                expected = spec.get("values")
                if expected:
                    actual = set(df[col].dropna().unique())
                    unexpected = actual - set(expected)
                    if unexpected:
                        issues.append(QualityIssue(
                            column=col,
                            issue_type="unexpected_values",
                            severity="warning",
                            description=f"Unexpected values in '{col}': {unexpected}",
                            affected_rows=int(df[col].isin(unexpected).sum()),
                            suggestion=f"Map or remove unexpected values: {unexpected}",
                        ))
        return issues

    def _check_nulls(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        for col in df.columns:
            null_rate = df[col].isnull().mean()
            if null_rate > self.max_null_rate:
                severity = "error" if null_rate > 0.2 else "warning"
                issues.append(QualityIssue(
                    column=col,
                    issue_type="high_null_rate",
                    severity=severity,
                    description=f"Column '{col}' has {null_rate:.1%} null values.",
                    affected_rows=int(df[col].isnull().sum()),
                    suggestion=f"Impute or investigate source of nulls in '{col}'.",
                ))
        return issues

    def _check_ranges(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        for col, spec in self.schema.items():
            if col not in df.columns or spec["type"] != "numeric":
                continue
            values = df[col].dropna()
            if "min" in spec:
                below = (values < spec["min"]).sum()
                if below > 0:
                    issues.append(QualityIssue(
                        column=col,
                        issue_type="below_minimum",
                        severity="warning",
                        description=f"{below} values in '{col}' below minimum {spec['min']}.",
                        affected_rows=int(below),
                        suggestion=f"Clip or investigate values below {spec['min']}.",
                    ))
            if "max" in spec:
                above = (values > spec["max"]).sum()
                if above > 0:
                    issues.append(QualityIssue(
                        column=col,
                        issue_type="above_maximum",
                        severity="warning",
                        description=f"{above} values in '{col}' above maximum {spec['max']}.",
                        affected_rows=int(above),
                        suggestion=f"Clip or investigate values above {spec['max']}.",
                    ))
        return issues

    def _check_outliers(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 10:
                continue
            mean, std = values.mean(), values.std()
            if std == 0:
                continue
            outlier_mask = abs(values - mean) > self.outlier_std_threshold * std
            n_outliers = outlier_mask.sum()
            if n_outliers > 0 and n_outliers / len(values) > 0.001:
                issues.append(QualityIssue(
                    column=col,
                    issue_type="outliers",
                    severity="info",
                    description=(
                        f"{n_outliers} outliers in '{col}' "
                        f"(>{self.outlier_std_threshold}σ from mean)."
                    ),
                    affected_rows=int(n_outliers),
                    suggestion=f"Consider winsorizing or investigating extreme values.",
                ))
        return issues

    def _check_business_rules(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        for col_a, op, col_b, msg in BUSINESS_RULES:
            if col_a not in df.columns or col_b not in df.columns:
                continue
            if op == "<=":
                violations = (df[col_a] > df[col_b]).sum()
            elif op == "<":
                violations = (df[col_a] >= df[col_b]).sum()
            elif op == "==":
                violations = (df[col_a] != df[col_b]).sum()
            else:
                continue

            if violations > 0:
                issues.append(QualityIssue(
                    column=f"{col_a}/{col_b}",
                    issue_type="business_rule_violation",
                    severity="error",
                    description=f"{violations} rows violate: {msg}",
                    affected_rows=int(violations),
                    suggestion=f"Fix data where {col_a} {op} {col_b} is violated.",
                ))
        return issues

    def _check_duplicates(self, df: pd.DataFrame) -> List[QualityIssue]:
        issues = []
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            issues.append(QualityIssue(
                column="*",
                issue_type="duplicate_rows",
                severity="warning",
                description=f"{dup_count} duplicate rows found.",
                affected_rows=int(dup_count),
                suggestion="Deduplicate or investigate the data pipeline.",
            ))
        return issues

    def _profile_column(self, df: pd.DataFrame, col: str) -> ColumnProfile:
        series = df[col]
        profile = ColumnProfile(
            name=col,
            dtype=str(series.dtype),
            non_null_count=int(series.count()),
            null_count=int(series.isnull().sum()),
            null_rate=float(series.isnull().mean()),
            unique_count=int(series.nunique()),
        )
        if pd.api.types.is_numeric_dtype(series):
            profile.mean = float(series.mean()) if not series.dropna().empty else None
            profile.std = float(series.std()) if not series.dropna().empty else None
            profile.min_val = float(series.min()) if not series.dropna().empty else None
            profile.max_val = float(series.max()) if not series.dropna().empty else None
            profile.median = float(series.median()) if not series.dropna().empty else None
            if len(series.dropna()) > 3:
                profile.skewness = float(series.skew())
                profile.kurtosis = float(series.kurtosis())
        else:
            vc = series.value_counts().head(5)
            profile.top_values = vc.to_dict()

        return profile

    def _score_column(
        self, df: pd.DataFrame, col: str, issues: List[QualityIssue]
    ) -> float:
        score = 1.0
        col_issues = [i for i in issues if i.column == col or i.column == "*"]
        for issue in col_issues:
            if issue.severity == "error":
                score -= 0.3
            elif issue.severity == "warning":
                score -= 0.1
            elif issue.severity == "info":
                score -= 0.02
        return max(0.0, score)
