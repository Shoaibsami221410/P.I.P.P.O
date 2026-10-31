"""
Symbolic Mathematics Engine for ACI.
Powered by SymPy for exact algebra, calculus, limits, and differential equations.
"""

from typing import Any, Dict, List, Optional, Union
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor
)
from app.computation.validator import ComputationValidator

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor
)

class SymbolicMathEngine:
    """
    Executes symbolic algebra, calculus, limits, and differential equations.
    """

    @staticmethod
    def _parse(expr_str: str) -> sp.Expr:
        sanitized = ComputationValidator.sanitize_math_expression(expr_str)
        return parse_expr(sanitized, transformations=TRANSFORMATIONS)

    def evaluate(self, expression: str, substitutions: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Evaluates an expression with optional variable substitutions and exact float conversion.
        """
        expr = self._parse(expression)
        if substitutions:
            sub_dict = {sp.Symbol(k): v for k, v in substitutions.items()}
            expr = expr.subs(sub_dict)

        exact_val = expr
        float_val = None
        try:
            evaluated = sp.N(expr, 10)
            float_val = float(evaluated)
        except Exception:
            pass

        return {
            "expression": expression,
            "exact": str(exact_val),
            "numerical_approximation": float_val,
            "is_integer": bool(exact_val.is_integer) if hasattr(exact_val, "is_integer") else False
        }

    def solve_equation(self, equation_str: str, variable: str = "x") -> Dict[str, Any]:
        """
        Solves algebraic equations like '2*x + 5 = 15' or 'x**2 - 4 = 0'.
        """
        clean = ComputationValidator.sanitize_math_expression(equation_str)
        import re
        clean = re.sub(r'^(?:solve|equation)\s*(?:the\s*)?(?:equation\s*)?', '', clean, flags=re.IGNORECASE).strip()
        var_symbol = sp.Symbol(variable)

        if "=" in clean:
            left_str, right_str = clean.split("=", 1)
            left_expr = parse_expr(left_str.strip(), transformations=TRANSFORMATIONS)
            right_expr = parse_expr(right_str.strip(), transformations=TRANSFORMATIONS)
            eq = sp.Eq(left_expr, right_expr)
        else:
            left_expr = parse_expr(clean, transformations=TRANSFORMATIONS)
            eq = sp.Eq(left_expr, 0)

        solutions = sp.solve(eq, var_symbol)
        sol_strs = [str(s) for s in solutions]
        sol_floats = []
        for s in solutions:
            try:
                sol_floats.append(float(sp.N(s)))
            except Exception:
                pass

        return {
            "equation": equation_str,
            "variable": variable,
            "solutions": sol_strs,
            "numerical_solutions": sol_floats,
            "solution_count": len(solutions)
        }

    def differentiate(self, expression: str, variable: str = "x", order: int = 1) -> Dict[str, Any]:
        """
        Computes the n-th derivative of an expression with respect to a variable.
        """
        expr = self._parse(expression)
        var = sp.Symbol(variable)
        derivative = sp.diff(expr, var, int(order))

        return {
            "expression": expression,
            "variable": variable,
            "order": order,
            "derivative": str(derivative),
            "simplified": str(sp.simplify(derivative))
        }

    def integrate(
        self,
        expression: str,
        variable: str = "x",
        lower_limit: Optional[float] = None,
        upper_limit: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Computes indefinite or definite integrals.
        """
        expr = self._parse(expression)
        var = sp.Symbol(variable)

        if lower_limit is not None and upper_limit is not None:
            # Definite integral
            val = sp.integrate(expr, (var, lower_limit, upper_limit))
            num_val = None
            try:
                num_val = float(sp.N(val))
            except Exception:
                pass
            return {
                "expression": expression,
                "variable": variable,
                "type": "definite",
                "lower_limit": lower_limit,
                "upper_limit": upper_limit,
                "exact": str(val),
                "numerical_value": num_val
            }
        else:
            # Indefinite integral
            val = sp.integrate(expr, var)
            return {
                "expression": expression,
                "variable": variable,
                "type": "indefinite",
                "antiderivative": f"{val} + C"
            }

    def compute_limit(self, expression: str, variable: str = "x", point: Union[float, str] = 0, direction: str = "+-") -> Dict[str, Any]:
        """
        Computes mathematical limits as variable approaches point.
        """
        expr = self._parse(expression)
        var = sp.Symbol(variable)

        if str(point).lower() in ["inf", "infinity", "+inf"]:
            target_pt = sp.oo
        elif str(point).lower() in ["-inf", "-infinity"]:
            target_pt = -sp.oo
        else:
            target_pt = float(point)

        dir_param = "+" if direction == "+" else ("-" if direction == "-" else "+-")
        lim = sp.limit(expr, var, target_pt, dir=dir_param)

        return {
            "expression": expression,
            "variable": variable,
            "point": str(point),
            "limit": str(lim)
        }

    def solve_ode(self, ode_expression: str, function_name: str = "y", variable: str = "x") -> Dict[str, Any]:
        """
        Solves Ordinary Differential Equations like 'y(x).diff(x) + 2*y(x) - 4'.
        """
        x = sp.Symbol(variable)
        y = sp.Function(function_name)(x)
        # Parse expression safely
        clean = ComputationValidator.sanitize_math_expression(ode_expression)
        parsed = parse_expr(clean, local_dict={function_name: sp.Function(function_name), variable: x}, transformations=TRANSFORMATIONS)

        sol = sp.dsolve(parsed, y)
        return {
            "ode": ode_expression,
            "solution": str(sol)
        }
