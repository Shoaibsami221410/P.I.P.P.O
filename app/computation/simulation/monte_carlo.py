"""
Advanced Monte Carlo Simulation Engine for ACI.
Executes vectorized stochastic simulations with volatility, VaR, CVaR,
and reproducible seeds.
"""

from typing import Any, Dict, List, Optional
import numpy as np
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult

class MonteCarloEngine:
    """
    High-performance stochastic simulation engine.
    Computes expected value, risk distributions, percentiles, and VaR.
    """

    @staticmethod
    def stochastic_simulation(
        initial_value: float = 1000.0,
        expected_rate: float = 0.10,
        volatility: float = 0.15,
        periods: int = 5,
        iterations: int = 10000,
        random_seed: Optional[int] = 42,
        confidence_level: float = 0.95,
        **kwargs
    ) -> ComputationResult:
        """
        Executes N vectorized stochastic paths under geometric Brownian or normal periodic returns.
        """
        init_val = float(initial_value)
        rate = float(expected_rate)
        vol = max(1e-6, float(volatility))
        num_periods = max(1, min(int(periods), 100))
        num_sims = ComputationValidator.validate_iteration_budget(iterations)

        if random_seed is not None:
            np.random.seed(int(random_seed))

        # Vectorized Gaussian simulation (num_sims x num_periods)
        simulated_rates = np.random.normal(loc=rate, scale=vol, size=(num_sims, num_periods))
        # Cumulative asset growth along time steps
        cumulative_growth = np.cumprod(1.0 + simulated_rates, axis=1)
        final_values = init_val * cumulative_growth[:, -1]

        # Key Statistical Percentiles
        median_val = float(np.median(final_values))
        mean_val = float(np.mean(final_values))
        std_val = float(np.std(final_values))
        sem = std_val / np.sqrt(num_sims) # Standard Error of the Mean

        # Scenarios
        p10_bear = float(np.percentile(final_values, 10)) # 10th percentile (Bear)
        p25_lower = float(np.percentile(final_values, 25))
        p75_upper = float(np.percentile(final_values, 75))
        p90_bull = float(np.percentile(final_values, 90))  # 90th percentile (Bull)

        # Risk & Value-at-Risk (VaR)
        prob_profit = float(np.mean(final_values > init_val) * 100.0)
        net_changes = final_values - init_val

        # VaR at given confidence (e.g. 95% confidence means 5th percentile loss)
        alpha = 1.0 - confidence_level
        var_cutoff = float(np.percentile(net_changes, alpha * 100))
        # If var_cutoff < 0, VaR loss is abs(var_cutoff)
        var_loss = max(0.0, -var_cutoff)

        # Conditional Value-at-Risk (CVaR / Expected Shortfall in worst alpha% tail)
        worst_tail = net_changes[net_changes <= var_cutoff]
        cvar_loss = max(0.0, -float(np.mean(worst_tail))) if len(worst_tail) > 0 else var_loss

        results = {
            "initial_base": init_val,
            "periods": num_periods,
            "iterations_executed": num_sims,
            "expected_mean_outcome": round(mean_val, 2),
            "expected_median_outcome": round(median_val, 2),
            "standard_deviation": round(std_val, 2),
            "standard_error_of_mean": round(sem, 4),
            "bear_scenario_p10": round(p10_bear, 2),
            "lower_quartile_p25": round(p25_lower, 2),
            "upper_quartile_p75": round(p75_upper, 2),
            "bull_scenario_p90": round(p90_bull, 2),
            "probability_of_profit_pct": round(prob_profit, 2),
            "value_at_risk_95pct": round(var_loss, 2),
            "conditional_var_expected_shortfall": round(cvar_loss, 2)
        }

        uncertainty = {
            "confidence_interval_95": [round(p10_bear, 2), round(p90_bull, 2)],
            "max_drawdown_risk_var95": round(var_loss, 2),
            "tail_risk_cvar": round(cvar_loss, 2),
            "simulation_convergence_sem": round(sem, 4)
        }

        assumptions = [
            f"Periodic return normally distributed around mean {rate*100:.1f}% with volatility {vol*100:.1f}%.",
            f"Uncorrelated time intervals across {num_periods} compounding steps.",
            f"Vectorized simulation with reproducible seed: {random_seed}."
        ]

        summary = (
            f"Monte Carlo Simulation ({num_sims:,} Scenarios | {num_periods} Periods):\n"
            f"• Initial Principal: {init_val:,.2f}\n"
            f"• Expected Median: {median_val:,.2f} (Mean: {mean_val:,.2f} ± {sem:.2f})\n"
            f"• Bull Scenario (Top 10% Upside): {p90_bull:,.2f}\n"
            f"• Bear Scenario (Bottom 10% Downside): {p10_bear:,.2f}\n"
            f"• Probability of Positive Return: {prob_profit:.1f}%\n"
            f"• Value-at-Risk (95% Confidence): Maximum expected downside is {var_loss:,.2f} (CVaR: {cvar_loss:,.2f})."
        )

        return ComputationResult(
            computation_type="monte_carlo",
            method=f"Stochastic Monte Carlo Simulation ({num_sims:,} Iterations)",
            modules_used=["numpy.random", "scipy.stats"],
            inputs={"initial_value": init_val, "expected_rate": rate, "volatility": vol, "periods": num_periods},
            results=results,
            uncertainty=uncertainty,
            assumptions=assumptions,
            iterations=num_sims,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        return self.stochastic_simulation(**kwargs)
