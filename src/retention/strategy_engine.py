"""
Retention Strategy Engine
===========================
Automated recommendation engine that maps churn risk factors to
actionable retention interventions.

Given a customer's churn probability, CLV, segment, and top risk factors,
the engine selects the optimal retention strategy from a playbook of
proven SaaS retention tactics:

Strategy Playbook:
  1. Proactive CSM Outreach — Assign dedicated success manager
  2. Usage Training — Schedule product training sessions
  3. Pricing Intervention — Offer discount, downgrade, or payment plan
  4. Feature Unlock — Grant access to premium features for trial
  5. Executive Escalation — VP/C-level outreach for enterprise accounts
  6. Automated Re-engagement — Drip email/in-app notification campaign
  7. Contract Lock-in — Offer annual commitment with discount
  8. Support Escalation — Priority support queue, dedicated engineer

Each strategy has an estimated cost, historical success rate, and
expected ROI calculated from CLV preservation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RetentionAction:
    """A single recommended retention action."""
    action_id: str
    name: str
    description: str
    priority: int  # 1 = highest
    estimated_cost: float
    estimated_success_rate: float
    expected_clv_saved: float
    target_risk_factors: List[str]
    channel: str  # "email", "phone", "in_app", "meeting"
    urgency: str  # "immediate", "within_24h", "within_week"
    automation_eligible: bool = False


@dataclass
class RetentionPlan:
    """Complete retention plan for a customer."""
    customer_id: str
    churn_probability: float
    clv_estimate: float
    risk_tier: str
    segment: str
    primary_action: RetentionAction
    secondary_actions: List[RetentionAction] = field(default_factory=list)
    estimated_total_cost: float = 0.0
    expected_roi: float = 0.0
    notes: str = ""


STRATEGY_PLAYBOOK = [
    {
        "action_id": "csm_outreach",
        "name": "Proactive CSM Outreach",
        "description": "Schedule 1:1 call with assigned Customer Success Manager to review account health and address concerns.",
        "base_cost": 150.0,
        "base_success_rate": 0.35,
        "triggers": ["engagement_score", "rfm_composite_score", "days_since_last_login"],
        "channel": "phone",
        "urgency_threshold": 0.5,
        "min_clv": 1000,
    },
    {
        "action_id": "usage_training",
        "name": "Product Training Session",
        "description": "Offer guided product walkthrough or training webinar to increase feature adoption.",
        "base_cost": 75.0,
        "base_success_rate": 0.30,
        "triggers": ["feature_adoption_rate", "low_adoption_flag", "product_depth_score"],
        "channel": "meeting",
        "urgency_threshold": 0.4,
        "min_clv": 500,
    },
    {
        "action_id": "pricing_intervention",
        "name": "Pricing Intervention",
        "description": "Offer tailored discount, plan downgrade, or flexible payment arrangement.",
        "base_cost": 500.0,
        "base_success_rate": 0.45,
        "triggers": ["monthly_charges", "payment_risk_score", "at_risk_payment_flag", "charge_growth_rate"],
        "channel": "email",
        "urgency_threshold": 0.6,
        "min_clv": 2000,
    },
    {
        "action_id": "feature_unlock",
        "name": "Premium Feature Trial",
        "description": "Grant temporary access to premium features to demonstrate additional value.",
        "base_cost": 200.0,
        "base_success_rate": 0.25,
        "triggers": ["feature_adoption_rate", "plan_tier", "engagement_score"],
        "channel": "in_app",
        "urgency_threshold": 0.35,
        "min_clv": 1000,
    },
    {
        "action_id": "exec_escalation",
        "name": "Executive Escalation",
        "description": "VP or C-level outreach for high-value enterprise accounts at critical risk.",
        "base_cost": 1000.0,
        "base_success_rate": 0.55,
        "triggers": ["churn_probability", "contract_type", "monthly_charges"],
        "channel": "meeting",
        "urgency_threshold": 0.75,
        "min_clv": 10000,
    },
    {
        "action_id": "reengagement_campaign",
        "name": "Automated Re-engagement",
        "description": "Launch personalized drip email and in-app notification campaign.",
        "base_cost": 25.0,
        "base_success_rate": 0.15,
        "triggers": ["days_since_last_login", "dormant_user_flag", "login_trend_30_90"],
        "channel": "email",
        "urgency_threshold": 0.3,
        "min_clv": 0,
        "automation_eligible": True,
    },
    {
        "action_id": "contract_lock",
        "name": "Contract Lock-in Offer",
        "description": "Offer annual/multi-year commitment with significant discount to reduce month-to-month churn.",
        "base_cost": 300.0,
        "base_success_rate": 0.40,
        "triggers": ["contract_type", "tenure_months", "contract_renewal_days_remaining"],
        "channel": "email",
        "urgency_threshold": 0.45,
        "min_clv": 3000,
    },
    {
        "action_id": "support_escalation",
        "name": "Priority Support Escalation",
        "description": "Move customer to priority support queue with dedicated technical engineer.",
        "base_cost": 250.0,
        "base_success_rate": 0.38,
        "triggers": ["support_tickets_last_3m", "high_support_flag", "support_burden_score"],
        "channel": "in_app",
        "urgency_threshold": 0.4,
        "min_clv": 1500,
    },
]


class RetentionStrategyEngine:
    """
    Recommends targeted retention actions based on customer risk profile.

    Uses a rule-based scoring system that considers:
    - Churn probability and risk tier
    - Customer lifetime value
    - Top risk factors from the churn model
    - Customer segment
    - Strategy cost vs expected ROI
    """

    def __init__(
        self,
        playbook: Optional[List[Dict]] = None,
        max_actions_per_customer: int = 3,
        min_roi_threshold: float = 1.0,
    ) -> None:
        self.playbook = playbook or STRATEGY_PLAYBOOK
        self.max_actions = max_actions_per_customer
        self.min_roi_threshold = min_roi_threshold

    def recommend(
        self,
        customer_id: str,
        churn_probability: float,
        clv_estimate: float,
        risk_tier: str,
        segment: str = "unknown",
        top_risk_factors: Optional[List[str]] = None,
    ) -> RetentionPlan:
        """
        Generate a retention plan for a single customer.

        Parameters
        ----------
        customer_id : str
        churn_probability : float (0–1)
        clv_estimate : float (USD)
        risk_tier : str ("low", "medium", "high", "critical")
        segment : str (customer segment label)
        top_risk_factors : list of feature names driving churn risk
        """
        risk_factors = top_risk_factors or []
        scored_actions = []

        for strategy in self.playbook:
            score = self._score_strategy(
                strategy, churn_probability, clv_estimate, risk_tier, risk_factors
            )
            if score <= 0:
                continue

            success_rate = self._adjust_success_rate(
                strategy["base_success_rate"], churn_probability, segment
            )
            expected_saved = clv_estimate * churn_probability * success_rate
            cost = strategy["base_cost"]
            roi = (expected_saved - cost) / max(cost, 1)

            if roi < self.min_roi_threshold and risk_tier not in ("high", "critical"):
                continue

            urgency = self._determine_urgency(churn_probability, strategy["urgency_threshold"])

            action = RetentionAction(
                action_id=strategy["action_id"],
                name=strategy["name"],
                description=strategy["description"],
                priority=0,
                estimated_cost=cost,
                estimated_success_rate=success_rate,
                expected_clv_saved=expected_saved,
                target_risk_factors=[f for f in risk_factors if f in strategy["triggers"]],
                channel=strategy["channel"],
                urgency=urgency,
                automation_eligible=strategy.get("automation_eligible", False),
            )
            scored_actions.append((score, roi, action))

        scored_actions.sort(key=lambda x: (-x[0], -x[1]))

        if not scored_actions:
            primary = RetentionAction(
                action_id="monitor",
                name="Continue Monitoring",
                description="No high-ROI intervention identified. Continue monitoring.",
                priority=1,
                estimated_cost=0,
                estimated_success_rate=0,
                expected_clv_saved=0,
                target_risk_factors=[],
                channel="none",
                urgency="within_week",
            )
            return RetentionPlan(
                customer_id=customer_id,
                churn_probability=churn_probability,
                clv_estimate=clv_estimate,
                risk_tier=risk_tier,
                segment=segment,
                primary_action=primary,
            )

        selected = scored_actions[: self.max_actions]
        for i, (_, _, action) in enumerate(selected):
            action.priority = i + 1

        primary = selected[0][2]
        secondary = [a for _, _, a in selected[1:]]
        total_cost = sum(a.estimated_cost for a in [primary] + secondary)
        total_saved = sum(a.expected_clv_saved for a in [primary] + secondary)
        expected_roi = (total_saved - total_cost) / max(total_cost, 1)

        plan = RetentionPlan(
            customer_id=customer_id,
            churn_probability=churn_probability,
            clv_estimate=clv_estimate,
            risk_tier=risk_tier,
            segment=segment,
            primary_action=primary,
            secondary_actions=secondary,
            estimated_total_cost=total_cost,
            expected_roi=expected_roi,
        )
        logger.info(
            "Retention plan for %s: primary=%s, ROI=%.1f%%",
            customer_id,
            primary.name,
            expected_roi * 100,
        )
        return plan

    def recommend_batch(
        self,
        df: pd.DataFrame,
        churn_col: str = "churn_probability",
        clv_col: str = "historical_clv",
        segment_col: str = "segment",
        customer_id_col: str = "customer_id",
    ) -> List[RetentionPlan]:
        """Generate retention plans for a batch of customers."""
        plans = []
        for _, row in df.iterrows():
            plan = self.recommend(
                customer_id=str(row.get(customer_id_col, row.name)),
                churn_probability=float(row.get(churn_col, 0.5)),
                clv_estimate=float(row.get(clv_col, 1000)),
                risk_tier=self._prob_to_tier(float(row.get(churn_col, 0.5))),
                segment=str(row.get(segment_col, "unknown")),
            )
            plans.append(plan)
        return plans

    def summarize_plans(self, plans: List[RetentionPlan]) -> Dict[str, Any]:
        """Aggregate summary statistics across all retention plans."""
        if not plans:
            return {}

        total_cost = sum(p.estimated_total_cost for p in plans)
        total_saved = sum(
            p.primary_action.expected_clv_saved
            + sum(a.expected_clv_saved for a in p.secondary_actions)
            for p in plans
        )
        action_counts: Dict[str, int] = {}
        for p in plans:
            aid = p.primary_action.action_id
            action_counts[aid] = action_counts.get(aid, 0) + 1

        return {
            "total_customers": len(plans),
            "total_estimated_cost": round(total_cost, 2),
            "total_expected_clv_saved": round(total_saved, 2),
            "aggregate_roi": round((total_saved - total_cost) / max(total_cost, 1), 2),
            "primary_action_distribution": action_counts,
            "avg_churn_probability": round(np.mean([p.churn_probability for p in plans]), 4),
            "avg_clv": round(np.mean([p.clv_estimate for p in plans]), 2),
        }

    def _score_strategy(
        self,
        strategy: Dict,
        churn_prob: float,
        clv: float,
        risk_tier: str,
        risk_factors: List[str],
    ) -> float:
        if clv < strategy.get("min_clv", 0):
            return 0.0

        score = 0.0
        trigger_match = sum(1 for t in strategy["triggers"] if t in risk_factors)
        score += trigger_match * 2.0

        tier_weights = {"low": 0.5, "medium": 1.0, "high": 2.0, "critical": 3.0}
        score += tier_weights.get(risk_tier, 1.0)

        score += churn_prob * 3.0
        score += min(clv / 5000, 3.0)

        return score

    def _adjust_success_rate(
        self, base_rate: float, churn_prob: float, segment: str
    ) -> float:
        adjusted = base_rate
        if churn_prob > 0.8:
            adjusted *= 0.7
        elif churn_prob < 0.4:
            adjusted *= 1.2

        segment_multipliers = {
            "Champions": 1.3,
            "Power Users": 1.2,
            "At Risk": 0.9,
            "Sleepers": 0.7,
            "New & Uncertain": 1.0,
            "Support Heavy": 0.85,
            "Price Sensitive": 0.8,
        }
        adjusted *= segment_multipliers.get(segment, 1.0)
        return min(adjusted, 0.9)

    @staticmethod
    def _determine_urgency(churn_prob: float, threshold: float) -> str:
        if churn_prob >= 0.75:
            return "immediate"
        elif churn_prob >= threshold:
            return "within_24h"
        return "within_week"

    @staticmethod
    def _prob_to_tier(prob: float) -> str:
        if prob >= 0.75:
            return "critical"
        elif prob >= 0.50:
            return "high"
        elif prob >= 0.25:
            return "medium"
        return "low"
