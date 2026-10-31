"""
Predictor Action for NOVA AI PET.
Powered by the Advanced Computational Intelligence (ACI) Simulation & Probability Engines.
"""

import math
import numpy as np
from app.core.logging import logger
from app.computation.orchestrator import aci_orchestrator
from app.computation.simulation.monte_carlo import MonteCarloEngine
from app.computation.probability.statistics import ProbabilityEngine

_mc_engine = MonteCarloEngine()
_prob_engine = ProbabilityEngine()

aci_orchestrator.register_engine("monte_carlo", _mc_engine)
aci_orchestrator.register_engine("probability", _prob_engine)

def run_predictive_simulation(
    prediction_type: str,
    description: str,
    initial_value: float = 1000.0,
    expected_rate: float = 0.10,
    volatility: float = 0.15,
    periods: int = 5,
    data_points: list = None,
    **kwargs
) -> str:
    """
    Executes advanced mathematical and statistical models to predict future trends,
    financial scenarios, risk probabilities, and growth projections using ACI Monte Carlo
    and probability engines.
    """
    try:
        p_type = (prediction_type or "monte_carlo").lower().strip()
        logger.info(f"[Predictor ACI] Running {p_type} for: {description}")

        # 1. MONTE CARLO STOCHASTIC SIMULATION
        if any(k in p_type for k in ["monte", "risk", "volatility", "stochastic"]):
            iterations = kwargs.get("iterations", 10000)
            res = _mc_engine.stochastic_simulation(
                initial_value=initial_value or 1000.0,
                expected_rate=expected_rate or 0.10,
                volatility=volatility or 0.15,
                periods=periods or 5,
                iterations=iterations,
                random_seed=kwargs.get("random_seed", 42)
            )
            return f"Goal: {description}\n" + res.summary

        # 2. BAYESIAN & PROBABILITY ANALYSIS
        elif any(k in p_type for k in ["bayes", "prior", "probability", "odds"]):
            prior = float(expected_rate if expected_rate is not None else 0.5)
            likelihood = float(kwargs.get("likelihood", 0.8))
            false_pos = float(volatility if volatility is not None else 0.1)
            res = _prob_engine.bayesian_update(
                prior=prior,
                likelihood=likelihood,
                false_positive_rate=false_pos,
                hypothesis_name=description
            )
            return res.summary

        # 3. HISTORICAL TREND REGRESSION FORECAST
        elif any(k in p_type for k in ["trend", "regression", "forecast"]) or (data_points and len(data_points) >= 3):
            if not data_points or len(data_points) < 3:
                return "Trend forecasting requires at least 3 historical data points in data_points."

            y = np.array([float(v) for v in data_points])
            x = np.arange(1, len(y) + 1)
            poly1 = np.polyfit(x, y, 1)
            slope = poly1[0]

            forecast_steps = max(1, int(periods or 5))
            future_x = np.arange(len(y) + 1, len(y) + 1 + forecast_steps)
            predictions = np.polyval(poly1, future_x)

            pred_list = [f"Step +{i+1}: {val:,.2f}" for i, val in enumerate(predictions)]
            trend_dir = "accelerating upwards" if slope > 0 else "declining"

            return (
                f"=== Statistical Trend Regression Forecast ===\n"
                f"Historical Baseline: {data_points}\n"
                f"Observed Velocity: {slope:+,.2f} per step ({trend_dir})\n"
                f"Future Predictions:\n" + "\n".join(pred_list) + "\n"
                f"Projected Milestone at Step {future_x[-1]}: {predictions[-1]:,.2f}"
            )

        # 4. COMPOUND GROWTH & MILESTONES
        else:
            p_periods = max(1, int(periods or 5))
            p_rate = float(expected_rate if expected_rate is not None else 0.10)
            init_val = float(initial_value if initial_value is not None else 1000.0)
            fv = init_val * ((1.0 + p_rate) ** p_periods)
            total_gain = fv - init_val
            doubling_time = math.log(2) / math.log(1 + p_rate) if p_rate > 0 else 0

            return (
                f"=== Compound Growth & Projection Model ===\n"
                f"Scenario: {description}\n"
                f"Principal: {init_val:,.2f} | Annual Rate: {p_rate*100:.1f}%\n"
                f"- Future Value after {p_periods} periods: {fv:,.2f}\n"
                f"- Total Accumulated Gain: {total_gain:,.2f} (+{(total_gain/init_val)*100:.1f}%)\n"
                f"- Doubling Time: Approx. {doubling_time:.1f} periods to double principal."
            )

    except Exception as e:
        logger.error(f"[Predictor ACI Error] {e}")
        return f"Prediction calculation failed: {e}"
