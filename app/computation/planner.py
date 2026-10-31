"""
Computational Planner for ACI.
Analyzes problem descriptions, detects necessary mathematical domains,
validates parameter completeness, and generates an execution plan.
"""

import re
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

class ParameterValidationError(ValueError):
    """Raised when required operation parameters are missing or invalid."""
    pass


def _validate_numerical_sequence(
    val: Any,
    name: str,
    op_name: str,
    min_length: int = 1
) -> List[float]:
    if val is None:
        raise ParameterValidationError(f"Missing required parameter '{name}' for operation '{op_name}'.")
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ParameterValidationError(
            f"Invalid parameter '{name}' for operation '{op_name}': must be a numerical sequence."
        )
    if len(val) < min_length:
        raise ParameterValidationError(
            f"Invalid parameter '{name}' for operation '{op_name}': requires at least {min_length} valid numeric values, got {len(val)}."
        )
    cleaned: List[float] = []
    for i, x in enumerate(val):
        if isinstance(x, bool) or not isinstance(x, (int, float, np.number)):
            raise ParameterValidationError(
                f"Invalid parameter '{name}' for operation '{op_name}': element at index {i} is not a valid number ({x!r})."
            )
        x_float = float(x)
        if math.isnan(x_float) or math.isinf(x_float):
            raise ParameterValidationError(
                f"Invalid parameter '{name}' for operation '{op_name}': element at index {i} is NaN or Infinity."
            )
        cleaned.append(x_float)
    return cleaned


def _validate_2d_numerical_matrix(
    val: Any,
    name: str,
    op_name: str,
    must_be_square: bool = False
) -> List[List[float]]:
    if val is None:
        raise ParameterValidationError(f"Missing required parameter '{name}' for operation '{op_name}'.")
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ParameterValidationError(
            f"Invalid parameter '{name}' for operation '{op_name}': must be a 2D numerical matrix."
        )
    if len(val) == 0:
        raise ParameterValidationError(
            f"Invalid parameter '{name}' for operation '{op_name}': matrix cannot be empty."
        )
    rows: List[List[float]] = []
    col_count: Optional[int] = None
    for r_idx, row in enumerate(val):
        if not isinstance(row, (list, tuple, np.ndarray)):
            raise ParameterValidationError(
                f"Invalid parameter '{name}' for operation '{op_name}': row {r_idx} must be a numerical sequence."
            )
        row_clean: List[float] = []
        for c_idx, x in enumerate(row):
            if isinstance(x, bool) or not isinstance(x, (int, float, np.number)):
                raise ParameterValidationError(
                    f"Invalid parameter '{name}' for operation '{op_name}': element at ({r_idx}, {c_idx}) is not a valid number ({x!r})."
                )
            x_float = float(x)
            if math.isnan(x_float) or math.isinf(x_float):
                raise ParameterValidationError(
                    f"Invalid parameter '{name}' for operation '{op_name}': element at ({r_idx}, {c_idx}) is NaN or Infinity."
                )
            row_clean.append(x_float)
        if col_count is None:
            col_count = len(row_clean)
            if col_count == 0:
                raise ParameterValidationError(
                    f"Invalid parameter '{name}' for operation '{op_name}': rows cannot be empty."
                )
        elif len(row_clean) != col_count:
            raise ParameterValidationError(
                f"Invalid parameter '{name}' for operation '{op_name}': row {r_idx} length ({len(row_clean)}) does not match row 0 length ({col_count})."
            )
        rows.append(row_clean)

    if must_be_square and (col_count is None or len(rows) != col_count):
        raise ParameterValidationError(
            f"Invalid parameter '{name}' for operation '{op_name}': {name} must be a square 2D matrix (got {len(rows)}x{col_count})."
        )
    return rows

VALID_DOMAIN_OPERATIONS: Dict[str, set] = {
    "mathematics": {
        "evaluate_expression",
        "solve_equation",
        "differentiate",
        "integrate",
        "compute_limit",
        "solve_linear_system"
    },
    "probability": {
        "analyze_distribution",
        "bayesian_update",
        "hypothesis_test"
    },
    "physics_simulation": {
        "projectile_motion",
        "harmonic_oscillator"
    },
    "monte_carlo": {
        "stochastic_simulation"
    },
    "optimization": {
        "linear_programming"
    },
    "network_analysis": {
        "shortest_path",
        "analyze_network_centrality"
    },
    "forecasting": {
        "trend_regression"
    }
}

OPERATION_TO_DOMAIN: Dict[str, str] = {}
for _dom, _ops in VALID_DOMAIN_OPERATIONS.items():
    for _op in _ops:
        OPERATION_TO_DOMAIN[_op] = _dom

MODULES_BY_DOMAIN: Dict[str, List[str]] = {
    "network_analysis": ["network"],
    "optimization": ["optimization"],
    "physics_simulation": ["simulation", "physics"],
    "probability": ["probability", "statistics"],
    "monte_carlo": ["simulation", "statistics"],
    "forecasting": ["prediction", "statistics"],
    "mathematics": ["mathematics", "sympy"],
    "unsupported": []
}

CONVERSATIONAL_PATTERNS = [
    r'^(?:hello|hi|hey|greetings|howdy|good\s+(?:morning|afternoon|evening))\b',
    r'^(?:how\s+are\s+you|who\s+are\s+you|what\s+is\s+your\s+name|tell\s+me\s+a\s+joke)\b',
    r'^(?:thanks|thank\s+you|bye|goodbye|see\s+you)\b'
]

MATH_OPERATORS_OR_FUNCS = [
    '+', '-', '*', '/', '^', '%', '**', '=',
    'sin', 'cos', 'tan', 'sqrt', 'log', 'exp', 'pi', 'abs',
    'derivative', 'integral', 'diff', 'integrate', 'solve', 'limit', 'matrix'
]

class ComputationPlan:
    def __init__(self, domain: str, operation: str, required_modules: List[str], parameters: Dict[str, Any]):
        self.domain = domain
        self.operation = operation
        self.required_modules = required_modules
        self.parameters = parameters

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "operation": self.operation,
            "required_modules": self.required_modules,
            "parameters": self.parameters
        }


class ComputationalPlanner:
    """
    Evaluates computational requests and determines the exact mathematical
    toolchain required to execute the solution.
    """

    @staticmethod
    def plan(
        task_description: str,
        explicit_operation: Optional[str] = None,
        explicit_domain: Optional[str] = None,
        **kwargs
    ) -> ComputationPlan:
        # 1. Input Validation
        if not isinstance(task_description, str):
            raise ValueError(f"Task description must be a string, got '{type(task_description).__name__}'.")

        desc_trimmed = task_description.strip()
        if not desc_trimmed:
            raise ValueError("Task description cannot be empty.")

        desc_lower = desc_trimmed.lower()
        op_lower = (explicit_operation or "").strip().lower()
        dom_lower = (explicit_domain or "").strip().lower()

        # 2. Explicit Overrides Validation
        domain: Optional[str] = None
        operation: Optional[str] = None

        if dom_lower and op_lower:
            if dom_lower not in VALID_DOMAIN_OPERATIONS:
                raise ValueError(f"Unsupported explicit domain: '{explicit_domain}'.")
            if op_lower not in VALID_DOMAIN_OPERATIONS[dom_lower]:
                raise ValueError(f"Invalid operation '{explicit_operation}' for domain '{explicit_domain}'.")
            domain = dom_lower
            operation = op_lower

        elif op_lower:
            if op_lower not in OPERATION_TO_DOMAIN:
                raise ValueError(f"Unsupported explicit operation: '{explicit_operation}'.")
            domain = OPERATION_TO_DOMAIN[op_lower]
            operation = op_lower

        elif dom_lower:
            if dom_lower not in VALID_DOMAIN_OPERATIONS:
                raise ValueError(f"Unsupported explicit domain: '{explicit_domain}'.")
            domain = dom_lower
            # Infer operation within the explicitly chosen domain
            operation = ComputationalPlanner._infer_operation_for_domain(domain, desc_lower, kwargs)

        # 3. Domain & Operation Inference via Disambiguated Heuristics
        if not domain or not operation:
            domain, operation = ComputationalPlanner._infer_domain_and_operation(desc_lower, kwargs)

        # 4. Handle Unsupported Non-Computational Requests Cleanly
        if domain == "unsupported":
            return ComputationPlan(
                domain="unsupported",
                operation="unsupported",
                required_modules=[],
                parameters={"error_message": f"No computational intent recognized for prompt: '{task_description}'."}
            )

        # 5. Parameter Preservation & Operation-Specific Defaults
        modules = MODULES_BY_DOMAIN.get(domain, ["computation"])
        params = ComputationalPlanner._prepare_parameters(domain, operation, desc_trimmed, kwargs)

        return ComputationPlan(
            domain=domain,
            operation=operation,
            required_modules=modules,
            parameters=params
        )

    @staticmethod
    def _infer_domain_and_operation(text: str, kwargs: Dict[str, Any]) -> tuple:
        """Disambiguates user text into a supported (domain, operation) pair."""

        # A. Non-computational Intent Detection
        is_conversational = any(re.search(pat, text) for pat in CONVERSATIONAL_PATTERNS)
        has_math_tokens = any(tok in text for tok in MATH_OPERATORS_OR_FUNCS) or bool(re.search(r'\d', text))
        if is_conversational and not has_math_tokens:
            return "unsupported", "unsupported"

        # B. Network Analysis
        is_explicit_graph_task = (
            "shortest path" in text or "dijkstra" in text or "network routing" in text or
            "betweenness" in text or "degree centrality" in text or
            ("network" in text and any(k in text for k in ["centrality", "hub", "node", "edge", "topology"])) or
            ("graph" in text and any(k in text for k in ["centrality", "hub", "node", "edge", "topology", "vertex", "vertices"]) and not any(k in text for k in ["plot", "curve", "trajectory", "sin", "cos"]))
        )
        if is_explicit_graph_task or ("nodes" in kwargs and "edges" in kwargs):
            if any(k in text for k in ["centrality", "hub", "betweenness", "degree"]):
                return "network_analysis", "analyze_network_centrality"
            return "network_analysis", "shortest_path"

        # C. Optimization
        if any(k in text for k in ["linear programming", "linprog", "simplex", "resource allocation", "objective function"]) or \
           (any(k in text for k in ["optimize", "optimization", "minimize", "maximize"]) and ("constraint" in text or "bounds" in kwargs or "objective" in kwargs)):
            return "optimization", "linear_programming"

        # D. Physics Simulation (Distinguished from Monte Carlo and Mathematics)
        # Check for damped harmonic oscillator
        if any(k in text for k in ["harmonic oscillator", "oscillator", "spring", "damping", "damped", "pendulum"]):
            return "physics_simulation", "harmonic_oscillator"

        # Check for projectile / ballistic motion
        if any(k in text for k in ["projectile", "ballistic", "launch angle", "trajectory", "aerodynamic drag", "gravity motion"]):
            return "physics_simulation", "projectile_motion"

        if "physics" in text and not ("monte carlo" in text or "simulate risk" in text):
            return "physics_simulation", "projectile_motion"

        # E. Probability & Statistics
        if any(k in text for k in ["hypothesis", "t-test", "student's t", "p-value", "significance test"]) or ("sample_data" in kwargs and "hypothesized_mean" in kwargs):
            return "probability", "hypothesis_test"

        if any(k in text for k in ["bayesian", "bayes", "prior", "posterior", "likelihood ratio", "false positive"]):
            return "probability", "bayesian_update"

        if any(k in text for k in ["distribution", "normal distribution", "gaussian", "binomial", "standard deviation", "variance", "confidence interval"]):
            return "probability", "analyze_distribution"

        # F. Monte Carlo Stochastic Simulation
        if any(k in text for k in ["monte carlo", "monte_carlo", "stochastic", "value-at-risk", "var simulation", "cvar"]) or \
           ("simulate" in text and any(k in text for k in ["risk", "portfolio", "return", "volatility", "scenarios", "paths"])):
            return "monte_carlo", "stochastic_simulation"

        # G. Time-Series Forecasting
        if any(k in text for k in ["forecast", "forecasting", "time series", "trend regression", "extrapolate", "future trajectory"]):
            return "forecasting", "trend_regression"

        # H. Mathematics (Symbolic & Numerical)
        # Check for linear system
        if any(k in text for k in ["linear system", "system of equations", "ax = b"]) or ("matrix_a" in kwargs and "vector_b" in kwargs):
            return "mathematics", "solve_linear_system"

        # Check for calculus: differentiation
        if any(k in text for k in ["derivative", "differentiate", "derive ", "gradient", "tangent"]):
            return "mathematics", "differentiate"

        # Check for calculus: integration
        if any(k in text for k in ["integral", "integrate", "antiderivative"]):
            return "mathematics", "integrate"

        # Check for calculus: limits
        if "limit" in text and ("approaches" in text or "as x" in text or "->" in text or "limit of" in text):
            return "mathematics", "compute_limit"

        # Check for equations (including symbolic ODEs)
        if "=" in text or "differential equation" in text or "ode" in text:
            return "mathematics", "solve_equation"

        # General mathematical expressions
        if has_math_tokens or any(k in text for k in ["calculate", "evaluate", "compute", "solve", "math", "percentage", "%"]):
            return "mathematics", "evaluate_expression"

        # Catch-all: unsupported non-computational query
        return "unsupported", "unsupported"

    @staticmethod
    def _infer_operation_for_domain(domain: str, text: str, kwargs: Dict[str, Any]) -> str:
        """Resolves the best operation within an explicitly provided domain."""
        if domain == "probability":
            if any(k in text for k in ["hypothesis", "t-test", "student"]) or "sample_data" in kwargs:
                return "hypothesis_test"
            if any(k in text for k in ["bayesian", "bayes", "prior"]):
                return "bayesian_update"
            return "analyze_distribution"

        if domain == "physics_simulation":
            if any(k in text for k in ["oscillator", "spring", "damping", "pendulum"]):
                return "harmonic_oscillator"
            return "projectile_motion"

        if domain == "network_analysis":
            if any(k in text for k in ["centrality", "hub", "betweenness"]):
                return "analyze_network_centrality"
            return "shortest_path"

        if domain == "mathematics":
            if ("matrix_a" in kwargs and "vector_b" in kwargs) or "linear system" in text:
                return "solve_linear_system"
            if any(k in text for k in ["diff", "derivative", "derive"]):
                return "differentiate"
            if any(k in text for k in ["integrate", "integral"]):
                return "integrate"
            if "limit" in text:
                return "compute_limit"
            if "=" in text:
                return "solve_equation"
            return "evaluate_expression"

        if domain == "optimization":
            return "linear_programming"

        if domain == "monte_carlo":
            return "stochastic_simulation"

        if domain == "forecasting":
            return "trend_regression"

        return next(iter(VALID_DOMAIN_OPERATIONS.get(domain, ["evaluate_expression"])))

    @staticmethod
    def _prepare_parameters(domain: str, operation: str, task_description: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Preserves all user kwargs and supplies operation-specific defaults without cross-polluting."""
        params = dict(kwargs)

        if domain == "probability":
            if operation == "analyze_distribution":
                params.setdefault("distribution_type", "normal")
                if "mean" not in kwargs:
                    m = re.search(r'\bmean\s*(?:=|is|:)?\s*([\d\.\-]+)', task_description, re.IGNORECASE)
                    if m:
                        params["mean"] = float(m.group(1))
                    else:
                        params.setdefault("mean", 0.0)
                if "std" not in kwargs:
                    s = re.search(r'\b(?:std|standard\s+deviation)\s*(?:=|is|:)?\s*([\d\.\-]+)', task_description, re.IGNORECASE)
                    if s:
                        params["std"] = float(s.group(1))
                    else:
                        params.setdefault("std", 1.0)
                params.setdefault("samples", 1000)
                params.setdefault("query_value", None)
            elif operation == "bayesian_update":
                params.setdefault("prior", 0.5)
                params.setdefault("likelihood", 0.8)
                params.setdefault("false_positive_rate", 0.1)
                params.setdefault("hypothesis_name", "H")
            elif operation == "hypothesis_test":
                sample_data = kwargs.get("sample_data")
                if sample_data is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'sample_data' for operation 'probability:hypothesis_test'."
                    )
                clean_data = _validate_numerical_sequence(
                    sample_data, "sample_data", "probability:hypothesis_test", min_length=3
                )
                params["sample_data"] = clean_data
                params.setdefault("hypothesized_mean", kwargs.get("hypothesized_mean", 0.0))
                params.setdefault("alternative", kwargs.get("alternative", "two-sided"))

        elif domain == "physics_simulation":
            if operation == "projectile_motion":
                params.setdefault("initial_velocity", 20.0)
                params.setdefault("launch_angle_deg", 45.0)
                params.setdefault("initial_height", 0.0)
                params.setdefault("gravity", 9.80665)
                params.setdefault("drag_coefficient", 0.0)
                params.setdefault("mass", 1.0)
            elif operation == "harmonic_oscillator":
                params.setdefault("mass", 1.0)
                params.setdefault("spring_k", kwargs.get("spring_constant", 10.0))
                params.setdefault("damping_c", kwargs.get("damping_coefficient", 0.5))
                params.setdefault("initial_x", kwargs.get("initial_displacement", 1.0))
                params.setdefault("initial_v", kwargs.get("initial_velocity", 0.0))
                params.setdefault("t_end", 10.0)

        elif domain == "network_analysis":
            params.setdefault("nodes", kwargs.get("nodes", []))
            params.setdefault("edges", kwargs.get("edges", []))
            params.setdefault("directed", kwargs.get("directed", False))
            if operation == "shortest_path":
                source = kwargs.get("source")
                if source is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'source' for operation 'network_analysis:shortest_path'."
                    )
                target = kwargs.get("target")
                if target is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'target' for operation 'network_analysis:shortest_path'."
                    )

                edges = kwargs.get("edges")
                if edges is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'edges' for operation 'network_analysis:shortest_path': a usable graph requires a non-empty collection of edges."
                    )
                if not isinstance(edges, (list, tuple)) or len(edges) == 0:
                    raise ParameterValidationError(
                        "Invalid parameter 'edges' for operation 'network_analysis:shortest_path': a usable graph requires a non-empty collection of edges."
                    )

                nodes = kwargs.get("nodes")
                graph_nodes = set(nodes) if (nodes and isinstance(nodes, (list, tuple, set))) else set()
                for e_idx, edge in enumerate(edges):
                    if not isinstance(edge, (list, tuple)) or len(edge) < 2:
                        raise ParameterValidationError(
                            f"Invalid parameter 'edges' for operation 'network_analysis:shortest_path': edge at index {e_idx} must have at least 2 endpoints (u, v)."
                        )
                    graph_nodes.add(edge[0])
                    graph_nodes.add(edge[1])

                if source not in graph_nodes:
                    raise ParameterValidationError(
                        f"Invalid parameter for operation 'network_analysis:shortest_path': source node '{source}' does not exist in the provided graph."
                    )
                if target not in graph_nodes:
                    raise ParameterValidationError(
                        f"Invalid parameter for operation 'network_analysis:shortest_path': target node '{target}' does not exist in the provided graph."
                    )

                params["source"] = source
                params["target"] = target
                params["edges"] = edges

        elif domain == "optimization":
            if operation == "linear_programming":
                objective = kwargs.get("objective")
                if objective is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'objective' for operation 'optimization:linear_programming'."
                    )
                clean_obj = _validate_numerical_sequence(
                    objective, "objective", "optimization:linear_programming", min_length=1
                )
                params["objective"] = clean_obj

                lhs_ineq = kwargs.get("lhs_ineq")
                rhs_ineq = kwargs.get("rhs_ineq")
                lhs_eq = kwargs.get("lhs_eq")
                rhs_eq = kwargs.get("rhs_eq")

                has_ineq = lhs_ineq is not None or rhs_ineq is not None
                has_eq = lhs_eq is not None or rhs_eq is not None

                if not has_ineq and not has_eq:
                    raise ParameterValidationError(
                        "Missing required constraint inputs for operation 'optimization:linear_programming': "
                        "must provide inequality constraints ('lhs_ineq' and 'rhs_ineq') or equality constraints ('lhs_eq' and 'rhs_eq')."
                    )

                if has_ineq:
                    if lhs_ineq is None or rhs_ineq is None:
                        missing_c = "rhs_ineq" if rhs_ineq is None else "lhs_ineq"
                        raise ParameterValidationError(
                            f"Incomplete inequality constraints for operation 'optimization:linear_programming': missing '{missing_c}'."
                        )
                    clean_lhs_ineq = _validate_2d_numerical_matrix(
                        lhs_ineq, "lhs_ineq", "optimization:linear_programming", must_be_square=False
                    )
                    clean_rhs_ineq = _validate_numerical_sequence(
                        rhs_ineq, "rhs_ineq", "optimization:linear_programming", min_length=1
                    )
                    if len(clean_lhs_ineq) != len(clean_rhs_ineq):
                        raise ParameterValidationError(
                            f"Dimension mismatch in inequality constraints for operation 'optimization:linear_programming': "
                            f"'lhs_ineq' rows ({len(clean_lhs_ineq)}) must match 'rhs_ineq' length ({len(clean_rhs_ineq)})."
                        )
                    if len(clean_lhs_ineq[0]) != len(clean_obj):
                        raise ParameterValidationError(
                            f"Dimension mismatch in inequality constraints for operation 'optimization:linear_programming': "
                            f"'lhs_ineq' column count ({len(clean_lhs_ineq[0])}) must match 'objective' dimension ({len(clean_obj)})."
                        )
                    params["lhs_ineq"] = clean_lhs_ineq
                    params["rhs_ineq"] = clean_rhs_ineq
                else:
                    params["lhs_ineq"] = None
                    params["rhs_ineq"] = None

                if has_eq:
                    if lhs_eq is None or rhs_eq is None:
                        missing_c = "rhs_eq" if rhs_eq is None else "lhs_eq"
                        raise ParameterValidationError(
                            f"Incomplete equality constraints for operation 'optimization:linear_programming': missing '{missing_c}'."
                        )
                    clean_lhs_eq = _validate_2d_numerical_matrix(
                        lhs_eq, "lhs_eq", "optimization:linear_programming", must_be_square=False
                    )
                    clean_rhs_eq = _validate_numerical_sequence(
                        rhs_eq, "rhs_eq", "optimization:linear_programming", min_length=1
                    )
                    if len(clean_lhs_eq) != len(clean_rhs_eq):
                        raise ParameterValidationError(
                            f"Dimension mismatch in equality constraints for operation 'optimization:linear_programming': "
                            f"'lhs_eq' rows ({len(clean_lhs_eq)}) must match 'rhs_eq' length ({len(clean_rhs_eq)})."
                        )
                    if len(clean_lhs_eq[0]) != len(clean_obj):
                        raise ParameterValidationError(
                            f"Dimension mismatch in equality constraints for operation 'optimization:linear_programming': "
                            f"'lhs_eq' column count ({len(clean_lhs_eq[0])}) must match 'objective' dimension ({len(clean_obj)})."
                        )
                    params["lhs_eq"] = clean_lhs_eq
                    params["rhs_eq"] = clean_rhs_eq
                else:
                    params["lhs_eq"] = None
                    params["rhs_eq"] = None

                params.setdefault("minimize", kwargs.get("minimize", True))
                if "bounds" in kwargs and kwargs["bounds"] is not None:
                    bounds = kwargs["bounds"]
                    if not isinstance(bounds, (list, tuple)):
                        raise ParameterValidationError(
                            "Invalid parameter 'bounds' for operation 'optimization:linear_programming': must be a list/tuple of bounds."
                        )
                    if len(bounds) != len(clean_obj):
                        raise ParameterValidationError(
                            f"Dimension mismatch in bounds for operation 'optimization:linear_programming': "
                            f"bounds count ({len(bounds)}) must match 'objective' dimension ({len(clean_obj)})."
                        )
                    params["bounds"] = bounds

        elif domain == "monte_carlo":
            params.setdefault("initial_value", 1000.0)
            params.setdefault("expected_rate", 0.10)
            params.setdefault("volatility", 0.15)
            params.setdefault("periods", 5)
            params.setdefault("iterations", 10000)
            params.setdefault("confidence_level", 0.95)

        elif domain == "forecasting":
            if operation == "trend_regression":
                # Validate periods strictly as a positive integer
                periods_val = 5
                if "periods" in kwargs:
                    raw_periods = kwargs["periods"]
                    if type(raw_periods) is not int:
                        raise ParameterValidationError(
                            f"Invalid parameter 'periods' for operation 'forecasting:trend_regression': "
                            f"periods must be a positive integer, got {type(raw_periods).__name__} ({raw_periods!r})."
                        )
                    if raw_periods <= 0:
                        raise ParameterValidationError(
                            f"Invalid parameter 'periods' for operation 'forecasting:trend_regression': "
                            f"periods must be a positive integer, got {raw_periods}."
                        )
                    periods_val = raw_periods

                # Validate model_order / order strictly as an integer in [1, 3]
                order_val = 1
                for param_name in ("model_order", "order"):
                    if param_name in kwargs:
                        raw_order = kwargs[param_name]
                        if type(raw_order) is not int:
                            raise ParameterValidationError(
                                f"Invalid parameter '{param_name}' for operation 'forecasting:trend_regression': "
                                f"{param_name} must be an integer, got {type(raw_order).__name__} ({raw_order!r})."
                            )
                        if raw_order < 1 or raw_order > 3:
                            raise ParameterValidationError(
                                f"Invalid parameter '{param_name}' for operation 'forecasting:trend_regression': "
                                f"{param_name} must be in supported range [1, 3], got {raw_order}."
                            )
                        order_val = raw_order

                # Mathematically correct minimum points: degree d needs at least d + 1 points; engine requires min 3
                min_required_points = max(3, order_val + 1)

                data_points = kwargs.get("data_points")
                if data_points is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'data_points' for operation 'forecasting:trend_regression'."
                    )
                clean_pts = _validate_numerical_sequence(
                    data_points, "data_points", "forecasting:trend_regression", min_length=1
                )
                if len(clean_pts) < min_required_points:
                    raise ParameterValidationError(
                        f"Invalid parameter 'data_points' for operation 'forecasting:trend_regression': "
                        f"model order {order_val} requires at least {min_required_points} data points, got {len(clean_pts)}."
                    )

                params["data_points"] = clean_pts
                params["periods"] = periods_val
                params["model_order"] = order_val
                params["order"] = order_val

        elif domain == "mathematics":
            raw_expr = kwargs.get("expression") or kwargs.get("equation") or task_description
            clean_expr = raw_expr
            clean_expr = re.sub(r'^(?:solve|calculate|evaluate|compute|find|equation)\s*(?:the\s*)?(?:equation\s*)?(?:differential\s+equation\s*|ode\s*)?', '', clean_expr, flags=re.IGNORECASE).strip()

            if operation == "differentiate":
                clean_expr = re.sub(r'^(?:derivative\s*of|diff|derive)\s*', '', clean_expr, flags=re.IGNORECASE).strip()
                clean_expr = re.sub(r'\s+with\s+respect\s+to\s+[a-zA-Z_]\w*$', '', clean_expr, flags=re.IGNORECASE).strip()
                params.setdefault("expression", clean_expr)
                params.setdefault("variable", "x")
                params.setdefault("order", 1)
            elif operation == "integrate":
                clean_expr = re.sub(r'^(?:integral\s*of|integrate)\s*', '', clean_expr, flags=re.IGNORECASE).strip()
                clean_expr = re.sub(r'\s+from\s+[\d\.\-]+.*$', '', clean_expr, flags=re.IGNORECASE).strip()
                clean_expr = re.sub(r'\s+d[a-zA-Z_]\w*$', '', clean_expr, flags=re.IGNORECASE).strip()
                params.setdefault("expression", clean_expr)
                params.setdefault("variable", "x")
                params.setdefault("lower_limit", None)
                params.setdefault("upper_limit", None)
            elif operation == "compute_limit":
                clean_expr = re.sub(r'^(?:limit\s*of|limit)\s*', '', clean_expr, flags=re.IGNORECASE).strip()
                clean_expr = re.sub(r'\s+as\s+[a-zA-Z_]\w*\s*->\s*.*$', '', clean_expr, flags=re.IGNORECASE).strip()
                params.setdefault("expression", clean_expr)
                params.setdefault("variable", "x")
                params.setdefault("point", 0)
                params.setdefault("direction", "+-")
            elif operation == "solve_equation":
                params.setdefault("equation", clean_expr)
                params.setdefault("variable", "x")
            elif operation == "solve_linear_system":
                matrix_a = kwargs.get("matrix_a")
                if matrix_a is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'matrix_a' for operation 'mathematics:solve_linear_system'."
                    )
                vector_b = kwargs.get("vector_b")
                if vector_b is None:
                    raise ParameterValidationError(
                        "Missing required parameter 'vector_b' for operation 'mathematics:solve_linear_system'."
                    )
                clean_a = _validate_2d_numerical_matrix(
                    matrix_a, "matrix_a", "mathematics:solve_linear_system", must_be_square=True
                )
                clean_b = _validate_numerical_sequence(
                    vector_b, "vector_b", "mathematics:solve_linear_system", min_length=1
                )
                if len(clean_b) != len(clean_a):
                    raise ParameterValidationError(
                        f"Dimension mismatch for operation 'mathematics:solve_linear_system': "
                        f"vector_b length ({len(clean_b)}) does not match matrix_a rows ({len(clean_a)})."
                    )
                params["matrix_a"] = clean_a
                params["vector_b"] = clean_b
            else:
                params.setdefault("expression", clean_expr)
                params.setdefault("substitutions", {})

        return params


computational_planner = ComputationalPlanner()
