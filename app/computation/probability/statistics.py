"""
Statistical Analysis and Probability Distributions Engine for ACI.
Powered by SciPy and NumPy for hypothesis testing, distributions, and confidence intervals.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import scipy.stats as stats
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult
from app.computation.probability.bayesian import BayesianInferenceEngine

class ProbabilityEngine:
    """
    Unified engine for Module B (Probability and Statistics).
    """

    def __init__(self):
        self.bayesian = BayesianInferenceEngine()

    def analyze_distribution(
        self,
        distribution_type: str = "normal",
        mean: float = 0.0,
        std: float = 1.0,
        samples: int = 1000,
        query_value: Optional[float] = None,
        **kwargs
    ) -> ComputationResult:
        """
        Analyzes standard continuous or discrete probability distributions.
        """
        dist_name = distribution_type.lower().strip()
        samples_n = ComputationValidator.validate_iteration_budget(samples)

        if dist_name == "normal":
            dist = stats.norm(loc=mean, scale=max(1e-6, std))
            ci_95 = dist.interval(0.95)
            pdf_at_q = float(dist.pdf(query_value)) if query_value is not None else None
            cdf_at_q = float(dist.cdf(query_value)) if query_value is not None else None
            p_exceed = 1.0 - cdf_at_q if cdf_at_q is not None else None

            results = {
                "distribution": "Normal (Gaussian)",
                "mean": mean,
                "standard_deviation": std,
                "confidence_interval_95": [round(ci_95[0], 4), round(ci_95[1], 4)],
                "query_value": query_value,
                "probability_density": pdf_at_q,
                "cumulative_probability_P_le_X": cdf_at_q,
                "exceedance_probability_P_gt_X": p_exceed
            }

        elif dist_name == "binomial":
            n = int(kwargs.get("trials", 10))
            p = float(kwargs.get("probability", 0.5))
            dist = stats.binom(n=n, p=p)
            k = int(query_value) if query_value is not None else int(n * p)
            pmf = float(dist.pmf(k))
            cdf = float(dist.cdf(k))

            results = {
                "distribution": "Binomial",
                "trials": n,
                "success_probability": p,
                "expected_successes": n * p,
                "variance": n * p * (1 - p),
                "query_successes": k,
                "probability_mass_P_X_eq_k": pmf,
                "cumulative_probability_P_le_k": cdf
            }

        else:
            raise ValueError(f"Unsupported distribution type: '{distribution_type}'.")

        summary = f"Probability Distribution Analysis ({dist_name.capitalize()}): "
        if query_value is not None and "exceedance_probability_P_gt_X" in results:
            summary += f"P(X > {query_value}) = {results['exceedance_probability_P_gt_X']*100:.2f}%. 95% CI: {results['confidence_interval_95']}."
        else:
            summary += f"Parameters: mean={mean}, std={std}."

        return ComputationResult(
            computation_type="probability",
            method=f"Statistical Distribution ({dist_name.capitalize()})",
            modules_used=["scipy.stats", "numpy"],
            inputs={"distribution_type": dist_name, "mean": mean, "std": std, "query_value": query_value},
            results=results,
            summary=summary
        )

    def bayesian_update(
        self,
        prior: float = 0.5,
        likelihood: float = 0.8,
        false_positive_rate: float = 0.1,
        hypothesis_name: str = "H",
        **kwargs
    ) -> ComputationResult:
        res = self.bayesian.update_hypothesis(prior, likelihood, false_positive_rate, hypothesis_name)
        return ComputationResult(
            computation_type="probability",
            method="Bayesian Evidence Updating",
            modules_used=["bayesian_inference"],
            inputs={"prior": prior, "likelihood": likelihood, "false_positive_rate": false_positive_rate},
            results=res,
            summary=res["verdict"]
        )

    def hypothesis_test(
        self,
        sample_data: List[float],
        hypothesized_mean: float = 0.0,
        alternative: str = "two-sided",
        **kwargs
    ) -> ComputationResult:
        """
        One-sample Student's t-test comparing sample data against a hypothesized mean.
        """
        data = ComputationValidator.validate_numerical_array(sample_data, min_length=3)
        n = len(data)
        mean = float(np.mean(data))
        std = float(np.std(data, ddof=1))
        t_stat, p_val = stats.ttest_1samp(data, popmean=float(hypothesized_mean), alternative=alternative)

        is_significant_5pct = bool(p_val < 0.05)
        is_significant_1pct = bool(p_val < 0.01)

        ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=std/np.sqrt(n))

        results = {
            "sample_size": n,
            "sample_mean": round(mean, 4),
            "sample_std": round(std, 4),
            "hypothesized_mean": hypothesized_mean,
            "t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_val), 6),
            "confidence_interval_95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "statistically_significant_at_0.05": is_significant_5pct,
            "statistically_significant_at_0.01": is_significant_1pct
        }

        verdict = "Statistically significant difference detected (p < 0.05)" if is_significant_5pct else "Insufficient evidence to reject null hypothesis (p >= 0.05)"
        summary = f"Student's t-test (N={n}, mean={mean:.2f} vs null={hypothesized_mean}): t={t_stat:.3f}, p={p_val:.4f}. {verdict}."

        return ComputationResult(
            computation_type="probability",
            method="Hypothesis Testing (Student's t-test)",
            modules_used=["scipy.stats"],
            inputs={"sample_size": n, "hypothesized_mean": hypothesized_mean},
            results=results,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        if "prior" in kwargs:
            return self.bayesian_update(**kwargs)
        elif "sample_data" in kwargs:
            return self.hypothesis_test(**kwargs)
        return self.analyze_distribution(**kwargs)
