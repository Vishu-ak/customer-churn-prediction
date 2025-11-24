"""
Synthetic Customer Churn Data Generator
========================================
Generates a realistic 200,000-row SaaS customer dataset with statistically
coherent relationships between features and the churn label.

Churn is driven by a latent score combining:
  - High support burden (frustrated customers)
  - Low feature adoption (underutilised product)
  - Month-to-month contracts (low switching cost)
  - High recency of last login (disengagement)
  - Payment failures (financial friction)
  - Low NPS (customer sentiment)

Usage:
  python scripts/generate_synthetic_data.py
  python scripts/generate_synthetic_data.py --n-samples 50000 --output data/raw/customers_small.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit  # sigmoid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "customers.csv"

# ---------------------------------------------------------------------------
# Constants / category definitions
# ---------------------------------------------------------------------------

CONTRACT_TYPES = ["Month-to-Month", "One Year", "Two Year"]
CONTRACT_PROBS = [0.50, 0.30, 0.20]

PAYMENT_METHODS = ["Credit Card", "Bank Transfer", "Electronic Check", "Mailed Check"]
PAYMENT_PROBS = [0.40, 0.25, 0.25, 0.10]

PLAN_TIERS = ["Starter", "Growth", "Professional", "Enterprise"]
PLAN_PROBS = [0.30, 0.35, 0.25, 0.10]

INDUSTRIES = [
    "Technology", "Finance", "Healthcare", "Retail",
    "Education", "Manufacturing", "Media", "Real Estate",
]
INDUSTRY_PROBS = [0.25, 0.15, 0.12, 0.12, 0.10, 0.10, 0.09, 0.07]

COMPANY_SIZES = ["1-10", "11-50", "51-200", "201-1000", "1000+"]
SIZE_PROBS = [0.15, 0.30, 0.30, 0.18, 0.07]

ACQ_CHANNELS = ["Organic", "Paid Search", "Referral", "Direct", "Partner"]
ACQ_PROBS = [0.30, 0.20, 0.25, 0.15, 0.10]


def generate_data(n_samples: int = 200_000, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic SaaS customer churn dataset.

    Parameters
    ----------
    n_samples : int
        Number of customer rows to generate.
    random_seed : int

    Returns
    -------
    pd.DataFrame with churned label and all features.
    """
    rng = np.random.default_rng(random_seed)
    logger.info("Generating %d synthetic customer records...", n_samples)

    # ------------------------------------------------------------------
    # 1. Categorical features
    # ------------------------------------------------------------------
    contract_type = rng.choice(CONTRACT_TYPES, n_samples, p=CONTRACT_PROBS)
    payment_method = rng.choice(PAYMENT_METHODS, n_samples, p=PAYMENT_PROBS)
    plan_tier = rng.choice(PLAN_TIERS, n_samples, p=PLAN_PROBS)
    industry = rng.choice(INDUSTRIES, n_samples, p=INDUSTRY_PROBS)
    company_size = rng.choice(COMPANY_SIZES, n_samples, p=SIZE_PROBS)
    acquisition_channel = rng.choice(ACQ_CHANNELS, n_samples, p=ACQ_PROBS)

    # ------------------------------------------------------------------
    # 2. Numeric features — built with realistic correlations
    # ------------------------------------------------------------------
    # Plan tier → base monthly charges
    plan_multiplier = np.select(
        [plan_tier == "Starter", plan_tier == "Growth",
         plan_tier == "Professional", plan_tier == "Enterprise"],
        [1.0, 2.5, 6.0, 20.0],
    )
    monthly_charges = np.abs(
        rng.normal(80, 30, n_samples) * plan_multiplier
    ).clip(9.99, 50_000)

    tenure_months = np.abs(rng.exponential(24, n_samples)).clip(0, 120).astype(int)

    total_charges = (
        monthly_charges * tenure_months
        * rng.uniform(0.9, 1.1, n_samples)  # small noise
    ).clip(0)

    # Seats scale with company size
    size_seat_map = {"1-10": 5, "11-50": 25, "51-200": 80, "201-1000": 300, "1000+": 800}
    seats_total_base = np.array([size_seat_map[s] for s in company_size])
    seats_total = np.maximum(
        1, (seats_total_base * rng.lognormal(0, 0.3, n_samples)).astype(int)
    )
    seats_used = np.minimum(
        seats_total,
        np.maximum(1, (seats_total * rng.beta(2, 1.5, n_samples)).astype(int)),
    )
    active_users_count = np.minimum(
        seats_used,
        np.maximum(1, (seats_used * rng.beta(3, 1, n_samples)).astype(int)),
    )

    # Login frequency (correlated with engagement)
    login_frequency_30d = np.abs(rng.negative_binomial(5, 0.3, n_samples)).clip(0, 500)
    login_frequency_90d = login_frequency_30d * rng.uniform(2.5, 3.5, n_samples)

    feature_adoption_rate = rng.beta(2, 2, n_samples).clip(0.01, 0.99)
    avg_session_duration_min = np.abs(rng.normal(12, 8, n_samples)).clip(0, 180)
    num_products_used = rng.integers(1, 9, n_samples)

    # Recency
    days_since_last_login = np.abs(rng.exponential(14, n_samples)).clip(0, 180).astype(int)

    # Support tickets (overdispersed, via negative binomial)
    support_tickets_last_3m = np.abs(rng.negative_binomial(1, 0.5, n_samples)).clip(0, 30)
    support_tickets_total = (
        support_tickets_last_3m * (tenure_months / 3 + 1) * rng.uniform(0.8, 1.2, n_samples)
    ).astype(int).clip(0)
    days_since_last_support = np.where(
        support_tickets_total > 0,
        np.abs(rng.exponential(60, n_samples)).clip(0, 730),
        730,
    ).astype(int)

    nps_score = np.clip(rng.normal(6.5, 2.0, n_samples), 0, 10).round(1)
    overage_charges_3m = np.where(
        rng.random(n_samples) < 0.15,
        np.abs(rng.exponential(50, n_samples)).clip(0, 2000),
        0.0,
    )
    failed_payments_3m = rng.choice([0, 1, 2, 3], n_samples, p=[0.80, 0.12, 0.05, 0.03])
    contract_renewal_days_remaining = np.where(
        contract_type == "Month-to-Month",
        rng.integers(0, 31, n_samples),
        rng.integers(0, 731, n_samples),
    )

    # ------------------------------------------------------------------
    # 3. Latent churn score → label
    # ------------------------------------------------------------------
    # Each coefficient is the log-odds contribution
    contract_coef = np.select(
        [contract_type == "Month-to-Month", contract_type == "One Year", contract_type == "Two Year"],
        [1.2, 0.0, -0.8],
    )
    payment_coef = np.where(payment_method == "Electronic Check", 0.4, 0.0)

    # Normalise continuous features to roughly [-1, 1]
    login_norm = 1.0 - login_frequency_30d.clip(0, 60) / 60.0    # low login → +churn
    adoption_inv = 1.0 - feature_adoption_rate                     # low adoption → +churn
    support_norm = support_tickets_last_3m.clip(0, 10) / 10.0      # high tickets → +churn
    recency_norm = days_since_last_login.clip(0, 90) / 90.0        # long since login → +churn
    failed_pay_norm = failed_payments_3m.clip(0, 3) / 3.0
    nps_inv = (10.0 - nps_score) / 10.0                           # low NPS → +churn
    tenure_inv = 1.0 - (tenure_months.clip(0, 48) / 48.0)         # shorter tenure → +churn

    logit = (
        -5.5                    # baseline intercept calibrated for ~22% base churn
        + 1.5 * contract_coef
        + 0.6 * payment_coef
        + 1.8 * adoption_inv
        + 1.2 * login_norm
        + 1.0 * support_norm
        + 1.5 * recency_norm
        + 1.0 * nps_inv
        + 0.6 * failed_pay_norm
        + 0.8 * tenure_inv
        + rng.normal(0, 0.4, n_samples)  # unexplained noise
    )

    churn_prob = expit(logit)
    churned = rng.random(n_samples) < churn_prob

    logger.info(
        "Churn rate: %.2f%% (%d / %d)",
        100 * churned.mean(), churned.sum(), n_samples,
    )

    # ------------------------------------------------------------------
    # 4. Assemble DataFrame
    # ------------------------------------------------------------------
    customer_ids = [f"CUST_{i:07d}" for i in range(1, n_samples + 1)]

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "support_tickets_last_3m": support_tickets_last_3m,
            "support_tickets_total": support_tickets_total,
            "login_frequency_30d": login_frequency_30d,
            "login_frequency_90d": login_frequency_90d.astype(int),
            "feature_adoption_rate": feature_adoption_rate.round(4),
            "num_products_used": num_products_used,
            "avg_session_duration_min": avg_session_duration_min.round(1),
            "days_since_last_login": days_since_last_login,
            "days_since_last_support": days_since_last_support,
            "nps_score": nps_score,
            "contract_renewal_days_remaining": contract_renewal_days_remaining,
            "overage_charges_3m": overage_charges_3m.round(2),
            "failed_payments_3m": failed_payments_3m,
            "active_users_count": active_users_count,
            "seats_used": seats_used,
            "seats_total": seats_total,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "plan_tier": plan_tier,
            "industry": industry,
            "company_size": company_size,
            "acquisition_channel": acquisition_channel,
            "churned": churned.astype(int),
        }
    )

    logger.info("Dataset shape: %s", df.shape)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic SaaS churn data")
    parser.add_argument(
        "--n-samples", type=int, default=200_000,
        help="Number of customer rows to generate (default: 200,000)"
    )
    parser.add_argument(
        "--output", type=str, default=str(DEFAULT_OUTPUT),
        help="Output CSV file path"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_data(n_samples=args.n_samples, random_seed=args.seed)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d rows to %s", len(df), output_path)
    print(f"\nDataset summary:\n{df.describe().round(2)}")
    print(f"\nChurn distribution:\n{df['churned'].value_counts()}")


if __name__ == "__main__":
    main()
