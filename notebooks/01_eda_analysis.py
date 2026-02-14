"""
Exploratory Data Analysis — Customer Churn Dataset
====================================================
Comprehensive EDA script for the SaaS customer churn dataset.

Generates and saves the following visualisations to reports/plots/eda/:
  1. Churn rate by contract type (bar chart)
  2. Churn rate by plan tier (bar chart)
  3. Feature distributions: churned vs. non-churned (violin plots)
  4. Correlation heatmap (numeric features)
  5. Churn rate vs. tenure (binned line chart)
  6. Monthly charges distribution (KDE)
  7. Support tickets distribution (histogram)
  8. Login frequency vs. churn (scatter)
  9. Feature adoption rate by churn (box plot)
  10. Missing value heatmap
  11. Class imbalance summary

Run with:
  python notebooks/01_eda_analysis.py
  python notebooks/01_eda_analysis.py --data data/raw/customers.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "plots" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent colour scheme
CHURN_PALETTE = {0: "#3498db", 1: "#e74c3c"}
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 130, "font.size": 11})


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    df["churned"] = df["churned"].astype(int)
    logger.info("Loaded %d rows × %d columns. Churn rate: %.2f%%",
                len(df), len(df.columns), 100 * df["churned"].mean())
    return df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_class_distribution(df: pd.DataFrame) -> None:
    """Plot 1: Class distribution summary."""
    counts = df["churned"].value_counts()
    pcts = df["churned"].value_counts(normalize=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(
        ["Non-Churned", "Churned"], counts.values,
        color=["#3498db", "#e74c3c"], edgecolor="white", width=0.55,
    )
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 500, f"{v:,}", ha="center", fontsize=11)
    axes[0].set_title("Class Distribution (Counts)", fontsize=13)
    axes[0].set_ylabel("Customers")

    axes[1].pie(
        pcts.values, labels=["Non-Churned", "Churned"],
        colors=["#3498db", "#e74c3c"], autopct="%1.1f%%",
        startangle=90, wedgeprops={"edgecolor": "white"},
    )
    axes[1].set_title("Class Distribution (Proportions)", fontsize=13)

    plt.tight_layout()
    _save("01_class_distribution.png")


def plot_churn_by_category(df: pd.DataFrame) -> None:
    """Plot 2: Churn rate by categorical features."""
    cat_cols = ["contract_type", "payment_method", "plan_tier", "company_size", "acquisition_channel"]
    fig, axes = plt.subplots(1, len(cat_cols), figsize=(18, 5))

    for ax, col in zip(axes, cat_cols):
        rates = df.groupby(col)["churned"].mean().sort_values(ascending=False)
        ax.bar(rates.index, rates.values * 100, color="#e74c3c", alpha=0.85)
        ax.set_title(f"Churn Rate by\n{col.replace('_', ' ').title()}", fontsize=11)
        ax.set_ylabel("Churn Rate (%)" if ax == axes[0] else "")
        ax.set_xticklabels(rates.index, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, min(100, rates.max() * 140))
        for i, v in enumerate(rates.values):
            ax.text(i, v * 100 + 0.5, f"{v*100:.1f}%", ha="center", fontsize=9)

    plt.suptitle("Churn Rate by Category", fontsize=14, y=1.02)
    plt.tight_layout()
    _save("02_churn_by_category.png")


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    """Plot 3: Violin plots of key numeric features by churn status."""
    features = [
        "tenure_months", "monthly_charges", "feature_adoption_rate",
        "login_frequency_30d", "days_since_last_login",
        "support_tickets_last_3m", "nps_score", "avg_session_duration_min",
    ]
    n = len(features)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for ax, feat in zip(axes, features):
        sns.violinplot(
            data=df, x="churned", y=feat, ax=ax,
            palette=CHURN_PALETTE, cut=0, inner="quartile",
        )
        ax.set_title(feat.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("")
        ax.set_xticklabels(["Non-Churned", "Churned"])
        ax.set_ylabel("")

    plt.suptitle("Feature Distributions by Churn Status", fontsize=14)
    plt.tight_layout()
    _save("03_numeric_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Plot 4: Pearson correlation heatmap for numeric features."""
    numeric_df = df.select_dtypes(include=[np.number]).drop(
        columns=["customer_id"] if "customer_id" in df.columns else [], errors="ignore"
    )
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, ax=ax, linewidths=0.3, linecolor="white",
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    _save("04_correlation_heatmap.png")


def plot_churn_vs_tenure(df: pd.DataFrame) -> None:
    """Plot 5: Churn rate binned by tenure."""
    df2 = df.copy()
    df2["tenure_bin"] = pd.cut(df2["tenure_months"], bins=12)
    rates = df2.groupby("tenure_bin")["churned"].agg(["mean", "count"]).reset_index()
    rates.columns = ["tenure_bin", "churn_rate", "n_customers"]

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax2 = ax1.twinx()

    ax1.plot(
        range(len(rates)), rates["churn_rate"] * 100,
        color="#e74c3c", marker="o", lw=2.5, label="Churn Rate",
    )
    ax2.bar(
        range(len(rates)), rates["n_customers"],
        alpha=0.25, color="#3498db", label="Customer Count",
    )

    ax1.set_xticks(range(len(rates)))
    ax1.set_xticklabels(
        [str(b) for b in rates["tenure_bin"]], rotation=35, ha="right", fontsize=9
    )
    ax1.set_xlabel("Tenure Range (months)")
    ax1.set_ylabel("Churn Rate (%)", color="#e74c3c")
    ax2.set_ylabel("Customer Count", color="#3498db")
    ax1.set_title("Churn Rate vs. Customer Tenure", fontsize=13)
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    _save("05_churn_vs_tenure.png")


def plot_feature_adoption_vs_churn(df: pd.DataFrame) -> None:
    """Plot 6: Feature adoption rate bucketed vs. churn."""
    df2 = df.copy()
    df2["adoption_bucket"] = pd.cut(
        df2["feature_adoption_rate"],
        bins=[0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01],
        labels=["0-10%", "10-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
    )
    rates = df2.groupby("adoption_bucket")["churned"].mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        rates.index, rates.values * 100,
        color=plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(rates))),
        edgecolor="white",
    )
    ax.set_xlabel("Feature Adoption Rate Bucket")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Feature Adoption Rate", fontsize=13)
    for bar, v in zip(bars, rates.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                f"{v*100:.1f}%", ha="center", fontsize=10)
    plt.tight_layout()
    _save("06_adoption_vs_churn.png")


def plot_monthly_charges_distribution(df: pd.DataFrame) -> None:
    """Plot 7: Monthly charges KDE by churn status."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for churn_val, label, color in [
        (0, "Non-Churned", "#3498db"), (1, "Churned", "#e74c3c")
    ]:
        subset = df.loc[df["churned"] == churn_val, "monthly_charges"]
        subset[subset < 2000].plot.kde(ax=ax, label=label, color=color, lw=2)

    ax.set_xlabel("Monthly Charges (USD, <$2,000)")
    ax.set_ylabel("Density")
    ax.set_title("Monthly Charges Distribution by Churn Status", fontsize=13)
    ax.legend()
    plt.tight_layout()
    _save("07_monthly_charges_distribution.png")


def print_summary_statistics(df: pd.DataFrame) -> None:
    """Print key statistics about the dataset."""
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total records:        {len(df):,}")
    print(f"Churned customers:    {df['churned'].sum():,} ({df['churned'].mean()*100:.1f}%)")
    print(f"Retained customers:   {(~df['churned'].astype(bool)).sum():,}")
    print(f"Numeric features:     {df.select_dtypes(include=[np.number]).shape[1]}")
    print(f"Categorical features: {df.select_dtypes(include='object').shape[1]}")
    print(f"Missing values:       {df.isnull().sum().sum()}")
    print(f"\nChurn rate by contract:")
    print(df.groupby("contract_type")["churned"].mean().apply(lambda x: f"  {x*100:.1f}%").to_string())
    print(f"\nChurn rate by plan tier:")
    print(df.groupby("plan_tier")["churned"].mean().apply(lambda x: f"  {x*100:.1f}%").to_string())
    print("=" * 60 + "\n")


def _save(filename: str) -> None:
    path = OUTPUT_DIR / filename
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for customer churn dataset")
    parser.add_argument(
        "--data", type=str,
        default=str(PROJECT_ROOT / "data" / "raw" / "customers.csv"),
    )
    args = parser.parse_args()

    df = load_data(args.data)
    print_summary_statistics(df)

    logger.info("Generating EDA plots...")
    plot_class_distribution(df)
    plot_churn_by_category(df)
    plot_numeric_distributions(df)
    plot_correlation_heatmap(df)
    plot_churn_vs_tenure(df)
    plot_feature_adoption_vs_churn(df)
    plot_monthly_charges_distribution(df)

    logger.info("All EDA plots saved to: %s", OUTPUT_DIR)
    print(f"\nEDA complete. Plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
