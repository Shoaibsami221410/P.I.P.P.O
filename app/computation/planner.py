"""
Computational Planner for ACI.
Analyzes problem descriptions, detects necessary mathematical domains,
validates parameter completeness, and generates an optimized execution DAG.
"""

import re
from typing import Any, Dict, List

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
    def plan(task_description: str, explicit_operation: str = None, **kwargs) -> ComputationPlan:
        desc_lower = (task_description or "").lower()
        op_lower = (explicit_operation or "").lower()
        text = f"{desc_lower} {op_lower}"

        # 1. GRAPH & NETWORK INTELLIGENCE
        if any(k in text for k in ["shortest path", "graph", "network", "dijkstra", "routing", "dependency", "nodes", "edges"]):
            domain = "network_analysis"
            operation = explicit_operation or "shortest_path"
            modules = ["network"]
            params = {
                "nodes": kwargs.get("nodes", []),
                "edges": kwargs.get("edges", []),
                "source": kwargs.get("source"),
                "target": kwargs.get("target"),
                "weighted": kwargs.get("weighted", True)
            }

        # 2. OPTIMIZATION & RESOURCE ALLOCATION
        elif any(k in text for k in ["optimize", "optimization", "minimize", "maximize", "resource allocation", "linear programming", "linprog", "constraints"]):
            domain = "optimization"
            operation = explicit_operation or "linear_programming"
            modules = ["optimization"]
            params = {
                "objective": kwargs.get("objective", []),
                "lhs_ineq": kwargs.get("lhs_ineq", []),
                "rhs_ineq": kwargs.get("rhs_ineq", []),
                "bounds": kwargs.get("bounds", []),
                "minimize": kwargs.get("minimize", True),
                "constraints_description": kwargs.get("constraints_description", "")
            }

        # 3. SCIENTIFIC & PHYSICS SIMULATION
        elif any(k in text for k in ["physics", "projectile", "motion", "velocity", "acceleration", "trajectory", "drag", "gravity", "oscillator", "differential equation", "lotka", "predator"]):
            domain = "physics_simulation"
            operation = explicit_operation or ("projectile_motion" if "projectile" in text or "angle" in text else "kinematics")
            modules = ["simulation", "physics"]
            params = {
                "initial_velocity": kwargs.get("initial_velocity", 20.0),
                "launch_angle_deg": kwargs.get("launch_angle_deg", 45.0),
                "initial_height": kwargs.get("initial_height", 0.0),
                "gravity": kwargs.get("gravity", 9.80665),
                "drag_coefficient": kwargs.get("drag_coefficient", 0.0),
                "time_step": kwargs.get("time_step", 0.01),
                "mass": kwargs.get("mass", 1.0)
            }

        # 4. PROBABILITY & BAYESIAN INFERENCE
        elif any(k in text for k in ["probability", "bayesian", "bayes", "prior", "posterior", "likelihood", "odds", "hypothesis", "confidence interval", "distribution", "variance"]):
            domain = "probability"
            operation = explicit_operation or ("bayesian_update" if "bayesian" in text or "prior" in text else "distribution_analysis")
            modules = ["probability", "statistics"]
            params = {
                "prior": kwargs.get("prior", 0.5),
                "likelihood": kwargs.get("likelihood", 0.8),
                "false_positive_rate": kwargs.get("false_positive_rate", 0.1),
                "distribution_type": kwargs.get("distribution_type", "normal"),
                "mean": kwargs.get("mean", 0.0),
                "std": kwargs.get("std", 1.0),
                "samples": kwargs.get("samples", 1000)
            }

        # 5. MONTE CARLO STOCHASTIC SIMULATION
        elif any(k in text for k in ["monte carlo", "monte_carlo", "simulate", "scenarios", "volatility", "risk analysis", "stochastic"]):
            domain = "monte_carlo"
            operation = explicit_operation or "stochastic_simulation"
            modules = ["simulation", "statistics"]
            params = {
                "initial_value": kwargs.get("initial_value", 1000.0),
                "expected_rate": kwargs.get("expected_rate", 0.10),
                "volatility": kwargs.get("volatility", 0.15),
                "periods": kwargs.get("periods", 5),
                "iterations": kwargs.get("iterations", 10000),
                "confidence_level": kwargs.get("confidence_level", 0.95)
            }

        # 6. TIME-SERIES & STATISTICAL FORECASTING
        elif any(k in text for k in ["forecast", "trend", "regression", "extrapolate", "time series", "future trajectory"]):
            domain = "forecasting"
            operation = explicit_operation or "trend_regression"
            modules = ["prediction", "statistics"]
            params = {
                "data_points": kwargs.get("data_points", []),
                "periods": kwargs.get("periods", 5),
                "model_order": kwargs.get("model_order", 1)
            }

        # 7. DEFAULT: ADVANCED SYMBOLIC & NUMERICAL MATHEMATICS
        else:
            domain = "mathematics"
            raw_expr = kwargs.get("expression") or task_description
            clean_expr = re.sub(r'^(?:solve|calculate|evaluate|compute|find|equation)\s*(?:the\s*)?(?:equation\s*)?', '', raw_expr, flags=re.IGNORECASE).strip()
            
            if explicit_operation:
                operation = explicit_operation
            elif "=" in clean_expr:
                operation = "solve_equation"
            elif any(k in text for k in ["diff", "derivative", "derive"]):
                operation = "differentiate"
                clean_expr = re.sub(r'^(?:derivative\s*of|diff|derive)\s*', '', clean_expr, flags=re.IGNORECASE).strip()
            elif any(k in text for k in ["integrate", "integral"]):
                operation = "integrate"
                clean_expr = re.sub(r'^(?:integral\s*of|integrate)\s*', '', clean_expr, flags=re.IGNORECASE).strip()
            elif "limit" in text:
                operation = "compute_limit"
            else:
                operation = "evaluate_expression"

            modules = ["mathematics", "sympy"]
            params = {
                "expression": clean_expr,
                "equation": clean_expr,
                "variable": kwargs.get("variable", "x"),
                "substitutions": kwargs.get("substitutions", {})
            }

        return ComputationPlan(
            domain=domain,
            operation=operation,
            required_modules=modules,
            parameters=params
        )

computational_planner = ComputationalPlanner()
