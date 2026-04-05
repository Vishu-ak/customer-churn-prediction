"""
Cohort Analysis Module
========================
Analyze churn patterns across customer cohorts defined by signup date,
plan tier, acquisition channel, or any categorical dimension.

Provides:
  1. Cohort retention curves — survival over time
  2. Churn rate comparison across cohorts
  3. Revenue retention analysis
  4. Cohort feature comparison (how do behavioral features differ?)
  5. Statistical significance testing between cohorts
  6. Automated insight generation

Use cases:
  - "Do customers acquired via referral have lower churn?"
  - "Is the Enterprise tier retaining better than Growth?"
  - "Has our onboarding improvement in Q3 reduced early churn?"
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class CohortAnalyzer:
    """
    Analyze churn and retention patterns across customer cohorts.

    Parameters
    ----------
    cohort_column : str
        Column used to define cohorts.
    churn_column : str
        Binary churn indicator column.
    """

    def __init__(
        self,
        cohort_column: str = "plan_tier",
        churn_column: str = "churned",
    ) -> None:
        self.cohort_column = cohort_column
        self.churn_column = churn_column
        self.cohort_stats_: Optional[pd.DataFrame] = None
        self.insights_: List[str] = []

    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run complete cohort analysis.

        Returns
        -------
        dict containing:
        - cohort_stats: DataFrame with per-cohort metrics
        - comparisons: pairwise statistical tests
        - insights: automated textual insights
        """
        if self.cohort_column not in df.columns:
            raise ValueError(f"Cohort column '{self.cohort_column}' not found.")
        if self.churn_column not in df.columns:
            raise ValueError(f"Churn column '{self.churn_column}' not found.")

        cohort_stats = self._compute_cohort_stats(df)
        comparisons = self._pairwise_comparisons(df)
        retention_curves = self._compute_retention_curves(df)
        feature_comparison = self._compare_features(df)
        insights = self._generate_insights(cohort_stats, comparisons)

        self.cohort_stats_ = cohort_stats
        self.insights_ = insights

        result = {
            "cohort_stats": cohort_stats,
            "comparisons": comparisons,
            "retention_curves": retention_curves,
            "feature_comparison": feature_comparison,
            "insights": insights,
        }

        logger.info(
            "Cohort analysis complete: %d cohorts, %d insights",
            len(cohort_stats),
            len(insights),
        )
        return result

    def _compute_cohort_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute summary statistics for each cohort."""
        stats_rows = []
        for cohort, group in df.groupby(self.cohort_column):
            n = len(group)
            churn_rate = group[self.churn_column].mean()
            churn_ci = 1.96 * np.sqrt(churn_rate * (1 - churn_rate) / max(n, 1))

            row: Dict[str, Any] = {
                "cohort": cohort,
                "size": n,
                "churn_rate": round(churn_rate, 4),
                "churn_rate_ci_lower": round(max(0, churn_rate - churn_ci), 4),
                "churn_rate_ci_upper": round(min(1, churn_rate + churn_ci), 4),
                "churned_count": int(group[self.churn_column].sum()),
                "retained_count": n - int(group[self.churn_column].sum()),
            }

            numeric_cols = ["tenure_months", "monthly_charges", "engagement_score",
                            "login_frequency_30d", "feature_adoption_rate", "nps_score"]
            for col in numeric_cols:
                if col in group.columns:
                    row[f"avg_{col}"] = round(group[col].mean(), 2)

            stats_rows.append(row)

        return pd.DataFrame(stats_rows).sort_values("churn_rate", ascending=False)

    def _pairwise_comparisons(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Perform pairwise chi-squared tests between cohort churn rates."""
        cohorts = df[self.cohort_column].unique()
        comparisons = []

        for i, c1 in enumerate(cohorts):
            for c2 in cohorts[i + 1:]:
                g1 = df[df[self.cohort_column] == c1][self.churn_column]
                g2 = df[df[self.cohort_column] == c2][self.churn_column]

                table = np.array([
                    [g1.sum(), len(g1) - g1.sum()],
                    [g2.sum(), len(g2) - g2.sum()],
                ])

                if table.min() >= 0 and table.sum() > 0:
                    chi2, p_value, _, _ = stats.chi2_contingency(table)
                else:
                    chi2, p_value = 0.0, 1.0

                comparisons.append({
                    "cohort_a": str(c1),
                    "cohort_b": str(c2),
                    "churn_rate_a": round(float(g1.mean()), 4),
                    "churn_rate_b": round(float(g2.mean()), 4),
                    "chi2_statistic": round(float(chi2), 4),
                    "p_value": round(float(p_value), 6),
                    "significant": p_value < 0.05,
                    "effect_size": round(abs(float(g1.mean()) - float(g2.mean())), 4),
                })

        return sorted(comparisons, key=lambda x: x["p_value"])

    def _compute_retention_curves(self, df: pd.DataFrame) -> Dict[str, List[float]]:
        """
        Compute synthetic retention curves based on tenure distribution.
        Approximates survival rates at monthly intervals.
        """
        if "tenure_months" not in df.columns:
            return {}

        curves = {}
        max_months = int(df["tenure_months"].max())

        for cohort, group in df.groupby(self.cohort_column):
            rates = []
            total = len(group)
            for month in range(1, min(max_months + 1, 37)):
                survived = (group["tenure_months"] >= month).sum()
                rates.append(round(survived / max(total, 1), 4))
            curves[str(cohort)] = rates

        return curves

    def _compare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compare feature distributions across cohorts."""
        numeric_features = [
            "tenure_months", "monthly_charges", "login_frequency_30d",
            "feature_adoption_rate", "support_tickets_last_3m",
            "nps_score", "days_since_last_login",
        ]
        available = [f for f in numeric_features if f in df.columns]

        records = []
        for cohort, group in df.groupby(self.cohort_column):
            for feat in available:
                records.append({
                    "cohort": cohort,
                    "feature": feat,
                    "mean": round(group[feat].mean(), 2),
                    "median": round(group[feat].median(), 2),
                    "std": round(group[feat].std(), 2),
                })

        return pd.DataFrame(records)

    def _generate_insights(
        self,
        cohort_stats: pd.DataFrame,
        comparisons: List[Dict],
    ) -> List[str]:
        """Generate human-readable insights from the analysis."""
        insights = []

        if len(cohort_stats) > 1:
            best = cohort_stats.iloc[-1]
            worst = cohort_stats.iloc[0]
            insights.append(
                f"Highest churn cohort: {worst['cohort']} ({worst['churn_rate']:.1%}), "
                f"Lowest: {best['cohort']} ({best['churn_rate']:.1%})"
            )

            diff = worst["churn_rate"] - best["churn_rate"]
            insights.append(
                f"Churn rate spread: {diff:.1%} between best and worst cohorts"
            )

        sig_comparisons = [c for c in comparisons if c["significant"]]
        if sig_comparisons:
            insights.append(
                f"{len(sig_comparisons)} statistically significant differences found "
                f"out of {len(comparisons)} pairwise comparisons"
            )
            top = sig_comparisons[0]
            insights.append(
                f"Most significant difference: {top['cohort_a']} vs {top['cohort_b']} "
                f"(p={top['p_value']:.4f}, effect={top['effect_size']:.1%})"
            )

        for _, row in cohort_stats.iterrows():
            if row["churn_rate"] > 0.35:
                insights.append(
                    f"ALERT: {row['cohort']} has critically high churn ({row['churn_rate']:.1%}). "
                    f"Investigate and prioritize retention for this segment."
                )

        return insights

    def analyze_by_tenure_cohort(
        self,
        df: pd.DataFrame,
        bins: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Analyze churn by tenure-based cohorts."""
        bins = bins or [0, 3, 6, 12, 24, 48, 999]
        labels = ["0-3m", "3-6m", "6-12m", "12-24m", "24-48m", "48m+"]

        df = df.copy()
        df["tenure_cohort"] = pd.cut(
            df["tenure_months"],
            bins=bins,
            labels=labels[: len(bins) - 1],
            include_lowest=True,
        )

        original = self.cohort_column
        self.cohort_column = "tenure_cohort"
        result = self.analyze(df)
        self.cohort_column = original
        return result
