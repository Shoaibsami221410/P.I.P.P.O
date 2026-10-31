"""
Bayesian Inference and Probabilistic Reasoning for ACI.
Calculates posterior probabilities, likelihood updates, and belief revision.
"""

from typing import Any, Dict, List, Optional
from app.computation.result_formatter import ComputationResult

class BayesianInferenceEngine:
    """
    Executes rigorous Bayesian belief revision and evidence updating.
    """

    @staticmethod
    def update_hypothesis(
        prior: float,
        likelihood: float,
        false_positive_rate: float,
        hypothesis_name: str = "H"
    ) -> Dict[str, Any]:
        """
        Calculates P(H | E) = P(E | H) * P(H) / [P(E | H)*P(H) + P(E | ~H)*P(~H)]
        """
        p_h = max(1e-6, min(float(prior), 1.0 - 1e-6))
        p_not_h = 1.0 - p_h

        p_e_given_h = max(0.0, min(float(likelihood), 1.0))
        p_e_given_not_h = max(0.0, min(float(false_positive_rate), 1.0))

        # Total probability of evidence P(E)
        p_e = (p_e_given_h * p_h) + (p_e_given_not_h * p_not_h)
        if p_e <= 0:
            posterior = 0.0
        else:
            posterior = (p_e_given_h * p_h) / p_e

        # Prior and Posterior Odds
        prior_odds = p_h / p_not_h
        bayes_factor = p_e_given_h / p_e_given_not_h if p_e_given_not_h > 0 else float("inf")
        posterior_odds = prior_odds * bayes_factor if bayes_factor != float("inf") else float("inf")

        belief_shift = posterior - p_h
        shift_direction = "strengthened" if belief_shift > 0 else ("weakened" if belief_shift < 0 else "unchanged")

        return {
            "hypothesis": hypothesis_name,
            "prior_probability": round(p_h, 4),
            "likelihood_P_E_given_H": round(p_e_given_h, 4),
            "false_positive_P_E_given_not_H": round(p_e_given_not_h, 4),
            "marginal_evidence_P_E": round(p_e, 4),
            "posterior_probability": round(posterior, 4),
            "bayes_factor": round(bayes_factor, 4) if bayes_factor != float("inf") else "infinity",
            "belief_shift_percentage": round(belief_shift * 100, 2),
            "verdict": f"Belief in '{hypothesis_name}' {shift_direction} from {p_h*100:.1f}% to {posterior*100:.1f}% (Bayes factor: {bayes_factor:.2f})."
        }

    @classmethod
    def sequential_update(
        cls,
        initial_prior: float,
        evidence_chain: List[Dict[str, float]],
        hypothesis_name: str = "H"
    ) -> Dict[str, Any]:
        """
        Updates belief sequentially across a chain of independent evidence observations.
        """
        current_prior = initial_prior
        history = []

        for i, ev in enumerate(evidence_chain):
            lh = ev.get("likelihood", 0.8)
            fp = ev.get("false_positive", 0.1)
            desc = ev.get("description", f"Evidence #{i+1}")

            res = cls.update_hypothesis(current_prior, lh, fp, hypothesis_name)
            res["evidence_step"] = desc
            history.append(res)
            current_prior = res["posterior_probability"]

        return {
            "initial_prior": initial_prior,
            "final_posterior": current_prior,
            "total_evidence_steps": len(evidence_chain),
            "history": history
        }
