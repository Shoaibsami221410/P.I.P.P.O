"""
Scientific Mathematics Unified Facade Engine for ACI.
Integrates symbolic SymPy mathematics with numerical SciPy/NumPy algorithms.
"""

from typing import Any, Dict, List, Optional, Union
from app.computation.mathematics.symbolic_math import SymbolicMathEngine
from app.computation.mathematics.numerical_methods import NumericalMethodsEngine
from app.computation.result_formatter import ComputationResult

class ScientificMathEngine:
    """
    Unified engine for Module A (Advanced Mathematics).
    """

    def __init__(self):
        self.symbolic = SymbolicMathEngine()
        self.numerical = NumericalMethodsEngine()

    def evaluate_expression(self, expression: str, substitutions: Optional[Dict[str, float]] = None, **kwargs) -> ComputationResult:
        res = self.symbolic.evaluate(expression, substitutions)
        val = res.get("numerical_approximation", res.get("exact"))
        summary = f"Evaluated expression '{expression}' -> Result: {val}"
        return ComputationResult(
            computation_type="mathematics",
            method="Symbolic & Numerical Evaluation",
            modules_used=["sympy", "numpy"],
            inputs={"expression": expression, "substitutions": substitutions},
            results=res,
            summary=summary
        )

    def solve_equation(self, equation: str, variable: str = "x", **kwargs) -> ComputationResult:
        res = self.symbolic.solve_equation(equation, variable)
        sols = res.get("solutions", [])
        summary = f"Solved equation '{equation}' for variable '{variable}' -> Solutions: {sols}"
        return ComputationResult(
            computation_type="mathematics",
            method="Algebraic Equation Solver",
            modules_used=["sympy"],
            inputs={"equation": equation, "variable": variable},
            results=res,
            summary=summary
        )

    def differentiate(self, expression: str, variable: str = "x", order: int = 1, **kwargs) -> ComputationResult:
        res = self.symbolic.differentiate(expression, variable, order)
        summary = f"d^{order}/d{variable}^{order} of ({expression}) = {res.get('derivative')}"
        return ComputationResult(
            computation_type="mathematics",
            method="Symbolic Calculus (Differentiation)",
            modules_used=["sympy"],
            inputs={"expression": expression, "variable": variable, "order": order},
            results=res,
            summary=summary
        )

    def integrate(self, expression: str, variable: str = "x", lower_limit: Optional[float] = None, upper_limit: Optional[float] = None, **kwargs) -> ComputationResult:
        res = self.symbolic.integrate(expression, variable, lower_limit, upper_limit)
        if lower_limit is not None and upper_limit is not None:
            summary = f"Integral of ({expression}) from {lower_limit} to {upper_limit} = {res.get('exact')} (~{res.get('numerical_value')})"
        else:
            summary = f"Indefinite integral of ({expression}) d{variable} = {res.get('antiderivative')}"
        return ComputationResult(
            computation_type="mathematics",
            method="Symbolic & Numerical Calculus (Integration)",
            modules_used=["sympy", "scipy"],
            inputs={"expression": expression, "variable": variable, "lower_limit": lower_limit, "upper_limit": upper_limit},
            results=res,
            summary=summary
        )

    def compute_limit(self, expression: str, variable: str = "x", point: Union[float, str] = 0, direction: str = "+-", **kwargs) -> ComputationResult:
        res = self.symbolic.compute_limit(expression, variable, point, direction)
        summary = f"Limit of ({expression}) as {variable} -> {point} = {res.get('limit')}"
        return ComputationResult(
            computation_type="mathematics",
            method="Calculus (Limits)",
            modules_used=["sympy"],
            inputs={"expression": expression, "variable": variable, "point": point, "direction": direction},
            results=res,
            summary=summary
        )

    def solve_linear_system(self, matrix_a: List[List[float]], vector_b: List[float], **kwargs) -> ComputationResult:
        res = self.numerical.solve_linear_system(matrix_a, vector_b)
        summary = f"Solved linear system Ax = b (dimension {res.get('matrix_shape')}) -> Solution vector: {res.get('solution')}"
        return ComputationResult(
            computation_type="mathematics",
            method="Linear Algebra System Solver",
            modules_used=["scipy.linalg", "numpy"],
            inputs={"matrix_a": matrix_a, "vector_b": vector_b},
            results=res,
            summary=summary
        )

    def solve(self, expression: str = None, **kwargs) -> ComputationResult:
        """Generic fallback solver."""
        if not expression and "task_description" in kwargs:
            expression = kwargs["task_description"]
        return self.evaluate_expression(expression or "0", **kwargs)
