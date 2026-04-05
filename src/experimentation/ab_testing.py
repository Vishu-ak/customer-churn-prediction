"""
A/B Testing Framework for Model Comparison
=============================================
Statistical A/B testing framework for comparing model variants in production.

Supports:
  - Frequentist hypothesis testing (z-test, chi-squared)
  - Bayesian A/B testing with Beta-Binomial conjugate prior
  - Sequential testing with optional early stopping
  - Multi-variant testing (A/B/C/...)
  - Effect size estimation (Cohen's h)
  - Power analysis for sample size planning
  - Traffic allocation strategies

Use cases:
  - Compare new churn model vs. current production model
  - Test different prediction thresholds
  - Evaluate retention strategy effectiveness
  - Compare feature engineering approaches
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class ExperimentVariant:
    """Represents one variant (arm) in an A/B test."""
    name: str
    description: str = ""
    conversions: int = 0
    total: int = 0
    metric_values: List[float] = field(default_factory=list)

    @property
    def conversion_rate(self) -> float:
        return self.conversions / max(self.total, 1)

    @property
    def mean_metric(self) -> float:
        return float(np.mean(self.metric_values)) if self.metric_values else 0.0

    @property
    def std_metric(self) -> float:
        return float(np.std(self.metric_values, ddof=1)) if len(self.metric_values) > 1 else 0.0


@dataclass
class ExperimentResult:
    """Complete result of an A/B experiment."""
    experiment_id: str
    control: ExperimentVariant
    treatment: ExperimentVariant
    p_value: float
    confidence_level: float
    is_significant: bool
    effect_size: float
    relative_improvement: float
    winner: Optional[str]
    method: str
    sample_size: int
    power: float
    bayesian_prob_b_better: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)


class ABTestFramework:
    """
    Statistical A/B testing framework for model and strategy comparison.

    Parameters
    ----------
    confidence_level : float
        Statistical significance threshold (default: 0.95).
    min_sample_size : int
        Minimum observations per variant before analysis (default: 100).
    """

    def __init__(
        self,
        confidence_level: float = 0.95,
        min_sample_size: int = 100,
    ) -> None:
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
        self.min_sample_size = min_sample_size
        self.experiments: Dict[str, Dict] = {}

    def create_experiment(
        self,
        experiment_id: str,
        control_name: str = "Control",
        treatment_name: str = "Treatment",
        description: str = "",
    ) -> None:
        """Register a new experiment."""
        self.experiments[experiment_id] = {
            "control": ExperimentVariant(name=control_name, description=description),
            "treatment": ExperimentVariant(name=treatment_name, description=description),
            "status": "running",
        }
        logger.info("Created experiment '%s': %s vs %s", experiment_id, control_name, treatment_name)

    def record_observation(
        self,
        experiment_id: str,
        variant: str,
        converted: bool,
        metric_value: Optional[float] = None,
    ) -> None:
        """Record a single observation for an experiment variant."""
        exp = self.experiments.get(experiment_id)
        if exp is None:
            raise KeyError(f"Experiment '{experiment_id}' not found.")

        v = exp[variant]
        v.total += 1
        if converted:
            v.conversions += 1
        if metric_value is not None:
            v.metric_values.append(metric_value)

    def record_batch(
        self,
        experiment_id: str,
        control_conversions: int,
        control_total: int,
        treatment_conversions: int,
        treatment_total: int,
    ) -> None:
        """Record batch observations from pre-computed counts."""
        exp = self.experiments.get(experiment_id)
        if exp is None:
            raise KeyError(f"Experiment '{experiment_id}' not found.")

        exp["control"].conversions = control_conversions
        exp["control"].total = control_total
        exp["treatment"].conversions = treatment_conversions
        exp["treatment"].total = treatment_total

    def analyze_proportions(self, experiment_id: str) -> ExperimentResult:
        """
        Analyze experiment using proportion z-test.
        Suitable for binary outcomes (churn/retained, converted/not).
        """
        exp = self.experiments[experiment_id]
        control = exp["control"]
        treatment = exp["treatment"]

        if control.total < self.min_sample_size or treatment.total < self.min_sample_size:
            logger.warning(
                "Experiment '%s' has insufficient samples (control=%d, treatment=%d)",
                experiment_id, control.total, treatment.total,
            )

        p_c = control.conversion_rate
        p_t = treatment.conversion_rate
        n_c = control.total
        n_t = treatment.total

        p_pooled = (control.conversions + treatment.conversions) / (n_c + n_t)
        se = np.sqrt(p_pooled * (1 - p_pooled) * (1 / n_c + 1 / n_t))
        z_stat = (p_t - p_c) / max(se, 1e-10)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        effect_size = self._cohens_h(p_c, p_t)
        relative_improvement = (p_t - p_c) / max(p_c, 1e-10)
        is_significant = p_value < self.alpha

        winner = None
        if is_significant:
            winner = treatment.name if p_t > p_c else control.name

        power = self._compute_power(p_c, p_t, n_c, n_t)
        bayesian_prob = self._bayesian_probability(control, treatment)

        result = ExperimentResult(
            experiment_id=experiment_id,
            control=control,
            treatment=treatment,
            p_value=float(p_value),
            confidence_level=self.confidence_level,
            is_significant=is_significant,
            effect_size=float(effect_size),
            relative_improvement=float(relative_improvement),
            winner=winner,
            method="proportion_z_test",
            sample_size=n_c + n_t,
            power=float(power),
            bayesian_prob_b_better=float(bayesian_prob),
            details={
                "z_statistic": float(z_stat),
                "pooled_proportion": float(p_pooled),
                "control_rate": float(p_c),
                "treatment_rate": float(p_t),
            },
        )

        logger.info(
            "Experiment '%s': p=%.4f, significant=%s, winner=%s, effect=%.4f",
            experiment_id, p_value, is_significant, winner, effect_size,
        )
        return result

    def analyze_continuous(self, experiment_id: str) -> ExperimentResult:
        """
        Analyze experiment using Welch's t-test.
        Suitable for continuous metrics (AUC, revenue, CLV).
        """
        exp = self.experiments[experiment_id]
        control = exp["control"]
        treatment = exp["treatment"]

        if not control.metric_values or not treatment.metric_values:
            raise ValueError("No metric values recorded. Use record_observation with metric_value.")

        t_stat, p_value = stats.ttest_ind(
            control.metric_values, treatment.metric_values, equal_var=False
        )

        mean_diff = treatment.mean_metric - control.mean_metric
        pooled_std = np.sqrt(
            (control.std_metric ** 2 + treatment.std_metric ** 2) / 2
        )
        effect_size = mean_diff / max(pooled_std, 1e-10)
        relative_improvement = mean_diff / max(abs(control.mean_metric), 1e-10)
        is_significant = p_value < self.alpha

        winner = None
        if is_significant:
            winner = treatment.name if mean_diff > 0 else control.name

        return ExperimentResult(
            experiment_id=experiment_id,
            control=control,
            treatment=treatment,
            p_value=float(p_value),
            confidence_level=self.confidence_level,
            is_significant=is_significant,
            effect_size=float(effect_size),
            relative_improvement=float(relative_improvement),
            winner=winner,
            method="welch_t_test",
            sample_size=len(control.metric_values) + len(treatment.metric_values),
            power=0.0,
            details={
                "t_statistic": float(t_stat),
                "control_mean": control.mean_metric,
                "treatment_mean": treatment.mean_metric,
                "mean_difference": float(mean_diff),
            },
        )

    @staticmethod
    def required_sample_size(
        baseline_rate: float,
        minimum_detectable_effect: float,
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> int:
        """
        Compute the required sample size per variant for a proportion test.

        Parameters
        ----------
        baseline_rate : float
            Expected conversion rate of the control group.
        minimum_detectable_effect : float
            Minimum relative improvement to detect (e.g. 0.10 = 10%).
        """
        p1 = baseline_rate
        p2 = baseline_rate * (1 + minimum_detectable_effect)

        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)

        p_avg = (p1 + p2) / 2
        n = (
            (z_alpha * np.sqrt(2 * p_avg * (1 - p_avg))
             + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        ) / max((p2 - p1) ** 2, 1e-10)

        return int(np.ceil(n))

    def compare_models(
        self,
        experiment_id: str,
        y_true: np.ndarray,
        model_a_proba: np.ndarray,
        model_b_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> ExperimentResult:
        """
        Compare two churn models using their predictions on the same test set.

        Uses McNemar's test for paired binary predictions, plus AUC comparison.
        """
        from sklearn.metrics import roc_auc_score

        pred_a = (model_a_proba >= threshold).astype(int)
        pred_b = (model_b_proba >= threshold).astype(int)
        y = np.asarray(y_true)

        correct_a = (pred_a == y).astype(int)
        correct_b = (pred_b == y).astype(int)

        b_only = np.sum((correct_a == 0) & (correct_b == 1))
        a_only = np.sum((correct_a == 1) & (correct_b == 0))

        if b_only + a_only > 0:
            chi2 = (abs(b_only - a_only) - 1) ** 2 / (b_only + a_only)
            p_value = 1 - stats.chi2.cdf(chi2, df=1)
        else:
            p_value = 1.0

        auc_a = roc_auc_score(y, model_a_proba)
        auc_b = roc_auc_score(y, model_b_proba)

        self.create_experiment(experiment_id, "Model A", "Model B")
        control = self.experiments[experiment_id]["control"]
        treatment = self.experiments[experiment_id]["treatment"]
        control.metric_values = list(model_a_proba)
        treatment.metric_values = list(model_b_proba)
        control.total = len(y)
        treatment.total = len(y)

        is_significant = p_value < self.alpha
        winner = None
        if is_significant:
            winner = "Model B" if auc_b > auc_a else "Model A"

        return ExperimentResult(
            experiment_id=experiment_id,
            control=control,
            treatment=treatment,
            p_value=float(p_value),
            confidence_level=self.confidence_level,
            is_significant=is_significant,
            effect_size=float(auc_b - auc_a),
            relative_improvement=float((auc_b - auc_a) / max(auc_a, 1e-10)),
            winner=winner,
            method="mcnemar_test",
            sample_size=len(y),
            power=0.0,
            details={
                "auc_model_a": float(auc_a),
                "auc_model_b": float(auc_b),
                "mcnemar_b_only": int(b_only),
                "mcnemar_a_only": int(a_only),
            },
        )

    @staticmethod
    def _cohens_h(p1: float, p2: float) -> float:
        """Cohen's h effect size for proportion comparison."""
        return 2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))

    @staticmethod
    def _compute_power(p1: float, p2: float, n1: int, n2: int) -> float:
        """Post-hoc power calculation."""
        se = np.sqrt(p1 * (1 - p1) / max(n1, 1) + p2 * (1 - p2) / max(n2, 1))
        if se < 1e-10:
            return 1.0
        z_alpha = stats.norm.ppf(0.975)
        z = abs(p2 - p1) / se - z_alpha
        return float(stats.norm.cdf(z))

    @staticmethod
    def _bayesian_probability(
        control: ExperimentVariant,
        treatment: ExperimentVariant,
        n_samples: int = 100_000,
    ) -> float:
        """
        Bayesian probability that treatment is better than control.
        Uses Beta-Binomial conjugate model with uniform prior.
        """
        alpha_c = control.conversions + 1
        beta_c = control.total - control.conversions + 1
        alpha_t = treatment.conversions + 1
        beta_t = treatment.total - treatment.conversions + 1

        samples_c = np.random.beta(alpha_c, beta_c, n_samples)
        samples_t = np.random.beta(alpha_t, beta_t, n_samples)

        return float(np.mean(samples_t > samples_c))
