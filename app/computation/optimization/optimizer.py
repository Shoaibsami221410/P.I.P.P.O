"""
Optimization Intelligence Engine for ACI.
Powered by SciPy Optimize for Linear Programming, Constrained Optimization,
and Resource Allocation.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import scipy.optimize as opt
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult

class OptimizationEngine:
    """
    Executes constrained optimization, linear programming, and cost/resource allocation.
    """

    @staticmethod
    def linear_programming(
        objective: List[float],
        lhs_ineq: Optional[List[List[float]]] = None,
        rhs_ineq: Optional[List[float]] = None,
        lhs_eq: Optional[List[List[float]]] = None,
        rhs_eq: Optional[List[float]] = None,
        bounds: Optional[List[List[Optional[float]]]] = None,
        minimize: bool = True,
        **kwargs
    ) -> ComputationResult:
        """
        Solves standard LP problem:
        Minimize: c^T * x
        Subject to: A_ub * x <= b_ub, A_eq * x == b_eq, bounds
        If maximize is desired, c is negated.
        """
        c = ComputationValidator.validate_numerical_array(objective)
        c_cost = c if minimize else -c

        A_ub = np.asarray(lhs_ineq, dtype=float) if lhs_ineq else None
        b_ub = np.asarray(rhs_ineq, dtype=float) if rhs_ineq else None
        A_eq = np.asarray(lhs_eq, dtype=float) if lhs_eq else None
        b_eq = np.asarray(rhs_eq, dtype=float) if rhs_eq else None

        # Format variable bounds (default: x >= 0)
        var_bounds = []
        if bounds and len(bounds) == len(c):
            for b in bounds:
                lb = b[0] if b[0] is not None else 0.0
                ub = b[1] if len(b) > 1 and b[1] is not None else None
                var_bounds.append((lb, ub))
        else:
            var_bounds = [(0, None) for _ in range(len(c))]

        res = opt.linprog(
            c=c_cost,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=var_bounds,
            method="highs"
        )

        if not res.success:
            return ComputationResult(
                computation_type="optimization",
                method="Linear Programming (HiGHS)",
                modules_used=["scipy.optimize.linprog"],
                inputs={"objective": objective, "minimize": minimize},
                results={"success": False, "status_message": res.message},
                success=False,
                summary=f"Optimization failed: {res.message}"
            )

        optimal_x = [round(float(val), 4) for val in res.x]
        optimal_obj = float(res.fun if minimize else -res.fun)

        results = {
            "optimal_decision_variables": optimal_x,
            "optimal_objective_value": round(optimal_obj, 4),
            "iterations": int(res.nit),
            "optimization_direction": "Minimization" if minimize else "Maximization",
            "slack": [round(float(s), 4) for s in res.slack] if res.slack is not None else []
        }

        summary = (
            f"Linear Programming Solution ({results['optimization_direction']}):\n"
            f"• Optimal Objective Value: {optimal_obj:,.4f}\n"
            f"• Decision Variables: x = {optimal_x}\n"
            f"• Solver: HiGHS (Iterations: {res.nit})"
        )

        return ComputationResult(
            computation_type="optimization",
            method="Linear Programming (HiGHS)",
            modules_used=["scipy.optimize.linprog"],
            inputs={"objective": objective, "minimize": minimize},
            results=results,
            iterations=res.nit,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        return self.linear_programming(**kwargs)
