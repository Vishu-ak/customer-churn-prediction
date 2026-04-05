"""
Campaign Optimization Engine
================================
Optimizes retention campaign targeting and budget allocation to maximize
the expected reduction in churn while respecting budget constraints.

Solves the real-world problem: "Given a fixed retention budget, which
customers should we target with which interventions to save the most
expected revenue?"

Approach:
  1. Score each customer by expected value saved (CLV × churn_prob × success_rate)
  2. Apply budget constraints using a greedy knapsack algorithm
  3. Allocate interventions to maximize total expected ROI
  4. Generate campaign reports with projected outcomes

Key outputs:
  - Prioritized target list with assigned interventions
  - Budget breakdown by intervention type
  - Projected churn reduction and revenue saved
  - Campaign performance tracking
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CampaignTarget:
    """A single customer targeted in a retention campaign."""
    customer_id: str
    churn_probability: float
    clv_estimate: float
    intervention: str
    intervention_cost: float
    expected_value_saved: float
    priority_rank: int
    segment: str = "unknown"


@dataclass
class CampaignPlan:
    """Complete campaign optimization output."""
    campaign_id: str
    total_budget: float
    allocated_budget: float
    remaining_budget: float
    targets: List[CampaignTarget]
    summary: Dict[str, Any]


INTERVENTION_COSTS = {
    "email_campaign": 5.0,
    "phone_outreach": 50.0,
    "csm_meeting": 150.0,
    "discount_offer": 200.0,
    "premium_trial": 100.0,
    "executive_call": 500.0,
    "onboarding_boost": 75.0,
    "support_upgrade": 100.0,
}

INTERVENTION_SUCCESS_RATES = {
    "email_campaign": 0.08,
    "phone_outreach": 0.20,
    "csm_meeting": 0.35,
    "discount_offer": 0.30,
    "premium_trial": 0.15,
    "executive_call": 0.45,
    "onboarding_boost": 0.25,
    "support_upgrade": 0.22,
}


class CampaignOptimizer:
    """
    Optimizes retention campaign targeting under budget constraints.

    Parameters
    ----------
    total_budget : float
        Maximum campaign budget in USD.
    min_churn_probability : float
        Minimum churn probability to consider a customer for targeting.
    min_expected_roi : float
        Minimum expected ROI for an intervention to be considered.
    """

    def __init__(
        self,
        total_budget: float = 50000.0,
        min_churn_probability: float = 0.25,
        min_expected_roi: float = 0.5,
        intervention_costs: Optional[Dict[str, float]] = None,
        intervention_success_rates: Optional[Dict[str, float]] = None,
    ) -> None:
        self.total_budget = total_budget
        self.min_churn_probability = min_churn_probability
        self.min_expected_roi = min_expected_roi
        self.costs = intervention_costs or INTERVENTION_COSTS
        self.success_rates = intervention_success_rates or INTERVENTION_SUCCESS_RATES

    def optimize(
        self,
        df: pd.DataFrame,
        churn_col: str = "churn_probability",
        clv_col: str = "historical_clv",
        customer_id_col: str = "customer_id",
        segment_col: Optional[str] = None,
    ) -> CampaignPlan:
        """
        Generate an optimized campaign plan.

        Parameters
        ----------
        df : pd.DataFrame
            Customer data with churn probabilities and CLV estimates.
        """
        eligible = df[df[churn_col] >= self.min_churn_probability].copy()

        if eligible.empty:
            return CampaignPlan(
                campaign_id=self._generate_id(),
                total_budget=self.total_budget,
                allocated_budget=0,
                remaining_budget=self.total_budget,
                targets=[],
                summary={"message": "No eligible customers found"},
            )

        scored = self._score_candidates(eligible, churn_col, clv_col, customer_id_col, segment_col)
        targets = self._allocate_budget(scored)

        allocated = sum(t.intervention_cost for t in targets)
        summary = self._build_summary(targets, allocated)

        plan = CampaignPlan(
            campaign_id=self._generate_id(),
            total_budget=self.total_budget,
            allocated_budget=round(allocated, 2),
            remaining_budget=round(self.total_budget - allocated, 2),
            targets=targets,
            summary=summary,
        )

        logger.info(
            "Campaign optimized: %d targets, $%.0f allocated, projected savings $%.0f",
            len(targets),
            allocated,
            summary.get("projected_revenue_saved", 0),
        )
        return plan

    def _score_candidates(
        self,
        df: pd.DataFrame,
        churn_col: str,
        clv_col: str,
        customer_id_col: str,
        segment_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Score each customer-intervention pair by expected value."""
        candidates = []

        for _, row in df.iterrows():
            churn_prob = float(row[churn_col])
            clv = float(row.get(clv_col, 1000))
            cust_id = str(row.get(customer_id_col, row.name))
            segment = str(row.get(segment_col, "unknown")) if segment_col else "unknown"

            best_intervention = None
            best_ev = -float("inf")

            for intervention, cost in self.costs.items():
                success_rate = self.success_rates.get(intervention, 0.1)
                success_rate = self._adjust_rate(success_rate, churn_prob, clv, intervention)

                expected_saved = clv * churn_prob * success_rate
                roi = (expected_saved - cost) / max(cost, 1)

                if roi >= self.min_expected_roi and (expected_saved - cost) > best_ev:
                    best_ev = expected_saved - cost
                    best_intervention = {
                        "customer_id": cust_id,
                        "churn_probability": churn_prob,
                        "clv": clv,
                        "intervention": intervention,
                        "cost": cost,
                        "expected_saved": expected_saved,
                        "ev_net": best_ev,
                        "segment": segment,
                    }

            if best_intervention:
                candidates.append(best_intervention)

        candidates.sort(key=lambda x: x["ev_net"], reverse=True)
        return candidates

    def _allocate_budget(self, scored: List[Dict]) -> List[CampaignTarget]:
        """Greedy knapsack: allocate budget to highest-value targets first."""
        targets = []
        remaining = self.total_budget

        for rank, candidate in enumerate(scored, 1):
            cost = candidate["cost"]
            if cost > remaining:
                continue

            targets.append(CampaignTarget(
                customer_id=candidate["customer_id"],
                churn_probability=candidate["churn_probability"],
                clv_estimate=candidate["clv"],
                intervention=candidate["intervention"],
                intervention_cost=cost,
                expected_value_saved=candidate["expected_saved"],
                priority_rank=rank,
                segment=candidate["segment"],
            ))
            remaining -= cost

            if remaining <= 0:
                break

        return targets

    def _build_summary(self, targets: List[CampaignTarget], allocated: float) -> Dict[str, Any]:
        if not targets:
            return {"message": "No targets allocated"}

        intervention_counts: Dict[str, int] = {}
        intervention_spend: Dict[str, float] = {}
        total_expected_saved = 0.0

        for t in targets:
            intervention_counts[t.intervention] = intervention_counts.get(t.intervention, 0) + 1
            intervention_spend[t.intervention] = (
                intervention_spend.get(t.intervention, 0) + t.intervention_cost
            )
            total_expected_saved += t.expected_value_saved

        return {
            "total_targets": len(targets),
            "total_cost": round(allocated, 2),
            "projected_revenue_saved": round(total_expected_saved, 2),
            "projected_roi": round(
                (total_expected_saved - allocated) / max(allocated, 1), 2
            ),
            "avg_churn_probability": round(
                np.mean([t.churn_probability for t in targets]), 4
            ),
            "avg_clv": round(np.mean([t.clv_estimate for t in targets]), 2),
            "intervention_distribution": intervention_counts,
            "intervention_spend": intervention_spend,
        }

    def _adjust_rate(
        self,
        base_rate: float,
        churn_prob: float,
        clv: float,
        intervention: str,
    ) -> float:
        """Adjust success rate based on customer characteristics."""
        adjusted = base_rate

        if churn_prob > 0.8:
            adjusted *= 0.7
        elif churn_prob < 0.4:
            adjusted *= 1.2

        if clv > 10000 and intervention in ("csm_meeting", "executive_call"):
            adjusted *= 1.3

        return min(adjusted, 0.8)

    @staticmethod
    def _generate_id() -> str:
        from datetime import datetime, timezone
        return f"campaign_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
