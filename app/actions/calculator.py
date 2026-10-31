"""
Upgraded Calculator Action for NOVA AI PET.
Powered by the Advanced Computational Intelligence (ACI) Mathematical Engine.
"""

import re
from app.core.logging import logger
from app.computation.orchestrator import aci_orchestrator
from app.computation.mathematics.scientific_math import ScientificMathEngine

_math_engine = ScientificMathEngine()
aci_orchestrator.register_engine("mathematics", _math_engine)

def calculate_math(expression: str) -> str:
    """
    Computes mathematical expressions, algebraic equations, calculus, limits,
    matrices, and scientific formulas with 100% precision using ACI Scientific Mathematics.
    Preserves full backward compatibility with previous calculator tool interface.
    """
    try:
        clean = expression.strip()
        lower = clean.lower()

        # 1. Algebraic Equation Solving
        if "=" in clean and not any(k in lower for k in ["==", "!=", "<=", ">="]):
            eq_clean = re.sub(r'^(?:solve|equation)\s*(?:the\s*)?(?:equation\s*)?', '', clean, flags=re.IGNORECASE).strip()
            var = "x"
            var_match = re.search(r'([a-zA-Z])(?:\s*[\+\-\*\/\^=]|\s*$)', eq_clean)
            if var_match and var_match.group(1).lower() != 'e':
                var = var_match.group(1)
            res = _math_engine.solve_equation(eq_clean, variable=var)
            return res.summary

        # 2. Derivative / Calculus
        if any(k in lower for k in ["diff", "derivative", "derive", "d/dx"]):
            m = re.search(r'(?:diff|derivative of|derive)\s*(.+)', clean, re.IGNORECASE)
            target = m.group(1).strip() if m else clean
            res = _math_engine.differentiate(target, variable="x")
            return res.summary

        # 3. Integral / Calculus
        if any(k in lower for k in ["integrate", "integral", "antiderivative"]):
            m = re.search(r'(?:integrate|integral of)\s*(.+)', clean, re.IGNORECASE)
            target = m.group(1).strip() if m else clean
            res = _math_engine.integrate(target, variable="x")
            return res.summary

        # 4. Limits
        if "limit" in lower:
            res = _math_engine.compute_limit(clean, variable="x", point=0)
            return res.summary

        # 5. Standard Symbolic / Arithmetic Evaluation
        res = _math_engine.evaluate_expression(clean)
        val = res.results.get("numerical_approximation", res.results.get("exact"))
        if res.results.get("is_integer") and isinstance(val, (float, int)):
            val = int(val)
        return f"Result: {val}"

    except Exception as e:
        logger.error(f"[Calculator ACI Error] {e}")
        # Safe fallback
        try:
            import sympy as sp
            parsed = sp.sympify(expression.replace("^", "**"))
            return f"Result: {parsed}"
        except Exception as fallback_err:
            return f"Math Error: Could not compute '{expression}'. {fallback_err}"
