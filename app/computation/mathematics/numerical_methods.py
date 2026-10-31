"""
Numerical Methods and Linear Algebra Engine for ACI.
Powered by SciPy and NumPy for numerical root finding, matrix algebra, and quadrature.
"""

from typing import Any, Dict, List, Union
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.integrate as integrate
from app.computation.validator import ComputationValidator

class NumericalMethodsEngine:
    """
    Executes numerical solving, linear algebra, and numerical quadrature.
    """

    @staticmethod
    def solve_linear_system(matrix_a: List[List[float]], vector_b: List[float]) -> Dict[str, Any]:
        """
        Solves linear system A * x = b.
        """
        A = ComputationValidator.validate_numerical_array(matrix_a)
        b = ComputationValidator.validate_numerical_array(vector_b)

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Coefficient matrix A must be a square 2D matrix.")
        if b.ndim != 1 or b.shape[0] != A.shape[0]:
            raise ValueError("Dimension mismatch between matrix A and vector b.")

        det = float(la.det(A))
        if abs(det) < 1e-12:
            raise ValueError("Matrix A is singular or near-singular (determinant is zero); cannot solve unique x.")

        x = la.solve(A, b)
        # Clean floating point precision noise
        x_clean = [round(float(val), 8) if abs(val - round(val)) < 1e-10 else float(val) for val in x]
        cond = float(np.linalg.cond(A))

        return {
            "matrix_shape": list(A.shape),
            "determinant": det,
            "condition_number": cond,
            "solution": x_clean
        }

    @staticmethod
    def matrix_decomposition(matrix_a: List[List[float]]) -> Dict[str, Any]:
        """
        Calculates eigenvalues, eigenvectors, trace, determinant, and inverse.
        """
        A = ComputationValidator.validate_numerical_array(matrix_a)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Matrix must be square for eigenvalue decomposition.")

        det = float(la.det(A))
        trace = float(np.trace(A))
        eigenvalues, eigenvectors = la.eig(A)

        inv_matrix = None
        if abs(det) > 1e-12:
            inv_matrix = la.inv(A).tolist()

        return {
            "determinant": det,
            "trace": trace,
            "is_invertible": bool(abs(det) > 1e-12),
            "inverse": inv_matrix,
            "eigenvalues": [complex(e).real if abs(complex(e).imag) < 1e-10 else str(complex(e)) for e in eigenvalues],
            "eigenvectors": eigenvectors.tolist()
        }

    @staticmethod
    def numerical_quadrature(expression: str, lower_limit: float, upper_limit: float) -> Dict[str, Any]:
        """
        Integrates a mathematical expression numerically using adaptive Gauss-Kronrod quadrature.
        """
        from sympy import sympify, lambdify, symbols
        clean_expr = ComputationValidator.sanitize_math_expression(expression)
        x = symbols('x')
        sym_expr = sympify(clean_expr)
        f = lambdify(x, sym_expr, modules=['numpy', 'scipy'])

        val, abserr = integrate.quad(f, float(lower_limit), float(upper_limit))
        return {
            "expression": expression,
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "integral_value": float(val),
            "estimated_error": float(abserr)
        }
