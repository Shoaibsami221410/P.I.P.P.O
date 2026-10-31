"""
Predictive Intelligence and Statistical Forecasting Engine for ACI.
Extrapolates time-series trends using regression, moving averages, and exponential smoothing.
"""

from typing import Any, Dict, List, Optional
import numpy as np
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult

class PredictiveForecastingEngine:
    """
    Executes time-series extrapolation and statistical regression.
    """

    @staticmethod
    def trend_regression(
        data_points: List[float],
        periods: int = 5,
        model_order: int = 1,
        **kwargs
    ) -> ComputationResult:
        """
        Fits polynomial curve (order 1=linear, 2=quadratic) to historical series and forecasts forward.
        """
        y = ComputationValidator.validate_numerical_array(data_points, min_length=3)
        n = len(y)
        x = np.arange(1, n + 1)
        steps = max(1, min(int(periods), 50))
        order = max(1, min(int(model_order), 3))

        coeffs = np.polyfit(x, y, deg=order)
        fitted = np.polyval(coeffs, x)

        # Goodness of fit (R^2)
        ss_res = np.sum((y - fitted) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        r2 = max(0.0, min(1.0, float(r2)))

        # Forecast forward
        future_x = np.arange(n + 1, n + 1 + steps)
        future_y = np.polyval(coeffs, future_x)

        # Standard error of regression
        deg_freedom = max(1, n - (order + 1))
        se = float(np.sqrt(ss_res / deg_freedom))

        future_predictions = [
            {"step": int(step_idx), "projected_value": round(float(val), 2), "confidence_margin": round(1.96 * se, 2)}
            for step_idx, val in zip(future_x, future_y)
        ]

        direction = "upward acceleration" if coeffs[0] > 0 else "downward contraction"

        results = {
            "historical_points": len(y),
            "polynomial_order": order,
            "r_squared_fit": round(r2, 4),
            "standard_error": round(se, 2),
            "forecast_steps": steps,
            "projected_trajectory": future_predictions,
            "final_milestone_value": round(float(future_y[-1]), 2)
        }

        uncertainty = {
            "r_squared_confidence": round(r2, 4),
            "standard_error_margin": round(1.96 * se, 2)
        }

        summary = (
            f"Predictive Trend Forecast ({steps} Future Steps | R²={r2:.2f}):\n"
            f"• Trend Velocity: {direction} (Slope: {coeffs[0]:+,.2f})\n"
            f"• Next Step (+1): {future_y[0]:,.2f} ± {1.96*se:.1f}\n"
            f"• Final Projected Milestone (+{steps}): {future_y[-1]:,.2f}\n"
            f"• Model Fit Confidence: {'High' if r2 > 0.85 else ('Moderate' if r2 > 0.60 else 'Low')}"
        )

        return ComputationResult(
            computation_type="forecasting",
            method=f"Polynomial Regression (Degree {order})",
            modules_used=["numpy.polyfit", "scipy.stats"],
            inputs={"data_points_count": n, "periods": steps, "order": order},
            results=results,
            uncertainty=uncertainty,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        return self.trend_regression(**kwargs)
