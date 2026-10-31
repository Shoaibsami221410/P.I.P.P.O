"""
Comprehensive Test Suite for Advanced Computational Intelligence (ACI) in NOVA AI PET.
"""

import pytest
import time
import numpy as np
from app.computation.validator import ComputationValidator, SecurityError
from app.computation.result_formatter import ComputationResult
from app.computation.planner import computational_planner, ParameterValidationError
from app.computation.orchestrator import aci_orchestrator

from app.computation.mathematics.scientific_math import ScientificMathEngine
from app.computation.probability.statistics import ProbabilityEngine
from app.computation.simulation.monte_carlo import MonteCarloEngine
from app.computation.simulation.physics_simulation import PhysicsSimulationEngine
from app.computation.optimization.optimizer import OptimizationEngine
from app.computation.network.graph_analysis import NetworkAnalysisEngine
from app.computation.prediction.forecasting import PredictiveForecastingEngine

from app.actions.calculator import calculate_math
from app.actions.predictor import run_predictive_simulation

# --- 1. VALIDATOR & SECURITY TESTS ---

def test_validator_sanitization():
    expr = ComputationValidator.sanitize_math_expression("25% of 1000 + 4^2")
    assert expr == "(25/100)*1000 + 4**2"

def test_validator_blocks_code_injection():
    with pytest.raises(SecurityError):
        ComputationValidator.sanitize_math_expression("__import__('os').system('dir')")

def test_validator_iteration_bounds():
    assert ComputationValidator.validate_iteration_budget(5) == 10 # Min bound
    assert ComputationValidator.validate_iteration_budget(1_000_000) == 500_000 # Max bound
    assert ComputationValidator.validate_iteration_budget(25000) == 25000

# --- 2. MATHEMATICAL ENGINE TESTS ---

def test_symbolic_algebra():
    engine = ScientificMathEngine()
    # Solve 5*x - 15 = 0
    res = engine.solve_equation("5*x - 15 = 0", variable="x")
    assert res.results["solutions"] == ["3"]

def test_symbolic_calculus():
    engine = ScientificMathEngine()
    # Derivative of x^3 + 2*x
    diff_res = engine.differentiate("x**3 + 2*x", variable="x")
    assert "3*x**2 + 2" in diff_res.results["derivative"]

    # Integral of 3*x^2 from 0 to 2 = [x^3] from 0 to 2 = 8
    int_res = engine.integrate("3*x**2", variable="x", lower_limit=0.0, upper_limit=2.0)
    assert abs(int_res.results["numerical_value"] - 8.0) < 1e-6

def test_linear_algebra_system():
    engine = ScientificMathEngine()
    # 2x + y = 8; x + 3y = 14 -> x=2, y=4
    res = engine.solve_linear_system([[2, 1], [1, 3]], [8, 14])
    assert res.results["solution"] == [2.0, 4.0]

def test_calculator_backward_compatibility():
    ans1 = calculate_math("50% of 600")
    assert "300" in ans1

    ans2 = calculate_math("solve 2*x + 10 = 20")
    assert "5" in ans2

# --- 3. PROBABILITY & STATISTICAL TESTS ---

def test_bayesian_inference():
    pe = ProbabilityEngine()
    # Rare condition: prior=0.01, test accuracy=90%, false positive=5%
    res = pe.bayesian_update(prior=0.01, likelihood=0.90, false_positive_rate=0.05, hypothesis_name="Condition")
    post = res.results["posterior_probability"]
    assert 0.14 < post < 0.17

def test_normal_distribution_analysis():
    pe = ProbabilityEngine()
    res = pe.analyze_distribution(distribution_type="normal", mean=100.0, std=15.0, query_value=115.0)
    assert abs(res.results["mean"] - 100.0) < 1e-6
    assert res.results["cumulative_probability_P_le_X"] > 0.80

# --- 4. MONTE CARLO SIMULATION TESTS ---

def test_monte_carlo_simulation():
    mc = MonteCarloEngine()
    res = mc.stochastic_simulation(
        initial_value=10000.0,
        expected_rate=0.10,
        volatility=0.15,
        periods=3,
        iterations=5000,
        random_seed=123
    )
    assert res.results["iterations_executed"] == 5000
    assert res.results["expected_median_outcome"] > 10000.0
    assert res.results["bear_scenario_p10"] < res.results["expected_median_outcome"] < res.results["bull_scenario_p90"]

def test_predictor_backward_compatibility():
    out = run_predictive_simulation(
        prediction_type="monte_carlo",
        description="Retirement Fund",
        initial_value=50000,
        expected_rate=0.08,
        volatility=0.12,
        periods=5
    )
    assert "Monte Carlo Simulation" in out
    assert "Expected Median" in out

# --- 5. SCIENTIFIC PHYSICS SIMULATION TESTS ---

def test_physics_projectile_motion():
    phys = PhysicsSimulationEngine()
    # Vacuum projectile: v0=20, theta=45 deg, g=9.80665 -> Range = v0^2 / g = 400 / 9.80665 = 40.788 m
    res = phys.projectile_motion(initial_velocity=20.0, launch_angle_deg=45.0, drag_coefficient=0.0)
    x_dist = res.results["horizontal_range_meters"]
    assert abs(x_dist - 40.79) < 0.1

def test_physics_harmonic_oscillator():
    phys = PhysicsSimulationEngine()
    res = phys.harmonic_oscillator(mass=1.0, spring_constant=25.0, damping_coefficient=1.0)
    assert res.results["natural_frequency_rad_s"] == 5.0
    assert "Underdamped" in res.results["damping_classification"]

# --- 6. OPTIMIZATION TESTS ---

def test_linear_programming_optimization():
    opt = OptimizationEngine()
    # Maximize profit: 3*x1 + 2*x2 (Minimize -3*x1 - 2*x2)
    # Subject to: 2*x1 + x2 <= 100, x1 + x2 <= 80
    res = opt.linear_programming(
        objective=[-3.0, -2.0],
        lhs_ineq=[[2.0, 1.0], [1.0, 1.0]],
        rhs_ineq=[100.0, 80.0],
        minimize=True
    )
    assert res.results["optimal_decision_variables"] == [20.0, 60.0]
    assert res.results["optimal_objective_value"] == -180.0

# --- 7. NETWORK & GRAPH TESTS ---

def test_network_shortest_path():
    net = NetworkAnalysisEngine()
    edges = [('S', 'A', 2), ('S', 'B', 5), ('A', 'B', 1), ('A', 'T', 7), ('B', 'T', 3)]
    res = net.shortest_path(source='S', target='T', edges=edges)
    assert res.results["optimal_path"] == ['S', 'A', 'B', 'T']
    assert res.results["total_weighted_distance"] == 6.0

# --- 8. PREDICTIVE FORECASTING TESTS ---

def test_predictive_forecasting():
    pred = PredictiveForecastingEngine()
    # Linear series: 10, 20, 30, 40, 50
    data = [10.0, 20.0, 30.0, 40.0, 50.0]
    res = pred.trend_regression(data_points=data, periods=2, model_order=1)
    assert res.results["r_squared_fit"] > 0.99
    assert abs(res.results["final_milestone_value"] - 70.0) < 0.1

# --- 9. AUTONOMOUS ORCHESTRATOR TESTS ---

def test_autonomous_orchestrator():
    # End-to-end task routing
    res = aci_orchestrator.execute("calculate derivative of sin(x) + x**2")
    assert res.success is True
    assert "2*x" in str(res.results)

# --- 10. RECURSIVE VALIDATION & AST SECURITY REGRESSION TESTS ---

def test_validate_output_rejects_nan_in_lists():
    is_valid, warnings = ComputationValidator.validate_output([1.0, float('nan'), 3.0])
    assert is_valid is False
    assert any("root[1]" in w and "NaN" in w for w in warnings)

def test_validate_output_rejects_inf_in_numpy_arrays():
    is_valid, warnings = ComputationValidator.validate_output(np.array([1.0, np.inf, 3.0]))
    assert is_valid is False
    assert any("Infinity" in w for w in warnings)

def test_validate_output_rejects_nested_dict_anomalies():
    is_valid, warnings = ComputationValidator.validate_output({"metrics": {"p50": float('nan')}})
    assert is_valid is False
    assert any("root.metrics.p50" in w and "NaN" in w for w in warnings)

def test_validate_output_handles_tuples():
    is_valid, warnings = ComputationValidator.validate_output((1.0, float('inf')))
    assert is_valid is False
    assert any("root[1]" in w and "Infinity" in w for w in warnings)

def test_validate_output_handles_nested_lists():
    is_valid, warnings = ComputationValidator.validate_output([[1.0], [2.0, [float('nan')]]])
    assert is_valid is False
    assert any("root[1][1][0]" in w and "NaN" in w for w in warnings)

def test_validate_output_handles_circular_references():
    cyclic_list = [1.0, 2.0]
    cyclic_list.append(cyclic_list)
    is_valid, warnings = ComputationValidator.validate_output(cyclic_list)
    assert is_valid is False
    assert any("Circular reference" in w for w in warnings)

def test_validate_output_handles_excessive_depth():
    deep_dict = cur = {}
    for _ in range(20):
        cur['step'] = {}
        cur = cur['step']
    is_valid, warnings = ComputationValidator.validate_output(deep_dict)
    assert is_valid is False
    assert any("exceeds maximum nesting depth" in w for w in warnings)

def test_validate_output_handles_nested_numpy_arrays():
    payload = {"data": {"grid": np.array([[1.0, 2.0], [np.nan, 4.0]])}}
    is_valid, warnings = ComputationValidator.validate_output(payload)
    assert is_valid is False
    assert any("root.data.grid" in w and "NaN" in w for w in warnings)

def test_validate_output_handles_complex_numbers():
    # Valid complex number
    valid, w1 = ComputationValidator.validate_output(3 + 4j)
    assert valid is True
    assert len(w1) == 0

    # Complex with NaN
    invalid, w2 = ComputationValidator.validate_output(complex(float('nan'), 1.0))
    assert invalid is False
    assert any("complex NaN" in w for w in w2)

def test_validate_output_rejects_unsupported_types():
    is_valid, warnings = ComputationValidator.validate_output(object())
    assert is_valid is False
    assert any("unsupported/uninspectable" in w for w in warnings)

def test_sanitize_blocks_whitespace_injection_eval():
    with pytest.raises(SecurityError):
        ComputationValidator.sanitize_math_expression('eval ("test")')

def test_sanitize_blocks_whitespace_injection_open():
    with pytest.raises(SecurityError):
        ComputationValidator.sanitize_math_expression('open  ("test")')

def test_sanitize_blocks_dunder_attribute_traversal():
    with pytest.raises(SecurityError):
        ComputationValidator.sanitize_math_expression("().__class__.__base__")

def test_sanitize_blocks_ast_complexity_limit():
    # Build excessively nested expression exceeding 120 nodes
    excessive_expr = "1 + " * 130 + "1"
    with pytest.raises(SecurityError):
        ComputationValidator.sanitize_math_expression(excessive_expr)

def test_sanitize_supports_single_equals_equations():
    clean = ComputationValidator.sanitize_math_expression("solve 2*x + 10 = 20")
    assert clean == "2*x + 10 = 20"

def test_sanitize_supports_ode_attribute_syntax():
    clean = ComputationValidator.sanitize_math_expression("y(x).diff(x) + 2*y(x) - 4")
    assert "y(x).diff(x)" in clean

# --- 11. RESULT FORMATTER & CANONICAL SCHEMA TESTS ---

def test_formatter_shared_references_preserved():
    from app.computation.result_formatter import to_serializable
    shared_list = [10, 20, 30]
    payload = {"source": shared_list, "target": shared_list}
    serialized = to_serializable(payload)
    assert serialized["source"] == [10, 20, 30]
    assert serialized["target"] == [10, 20, 30]

def test_formatter_circular_references_handled():
    from app.computation.result_formatter import to_serializable
    cyclic_list = [1, 2]
    cyclic_list.append(cyclic_list)
    serialized = to_serializable(cyclic_list)
    assert serialized[2]["_type"] == "circular_reference"

def test_formatter_strict_json_non_finite():
    import json
    from app.computation.result_formatter import to_serializable
    payload = {
        "nan_val": float('nan'),
        "pos_inf": float('inf'),
        "neg_inf": float('-inf'),
        "nested": [np.nan, np.inf]
    }
    serialized = to_serializable(payload)
    # Must encode strictly without raising ValueError when allow_nan=False
    encoded = json.dumps(serialized, allow_nan=False)
    assert "NaN" in encoded
    assert "Infinity" in encoded

def test_formatter_complex_numbers_python_and_numpy():
    import json
    from app.computation.result_formatter import to_serializable
    c_py = 3.5 - 2.5j
    c_np = np.complex128(1.0 + 4.0j)
    ser_py = to_serializable(c_py)
    ser_np = to_serializable(c_np)
    assert ser_py["_type"] == "complex"
    assert ser_py["real"] == 3.5
    assert ser_py["imag"] == -2.5
    assert ser_np["_type"] == "complex"
    assert json.dumps(ser_py, allow_nan=False)
    assert json.dumps(ser_np, allow_nan=False)

def test_formatter_complex_numbers_with_non_finite_components():
    import json
    from app.computation.result_formatter import to_serializable
    c_nan = complex(float('nan'), float('inf'))
    ser_c = to_serializable(c_nan)
    assert ser_c["_type"] == "complex"
    assert ser_c["real"]["_type"] == "non_finite"
    assert ser_c["imag"]["_type"] == "non_finite"
    # Strict JSON compatibility
    assert json.dumps(ser_c, allow_nan=False)

def test_formatter_validation_status_three_defaults():
    # 1. Clean success -> passed
    res_clean = ComputationResult("math", "add", ["test"], {}, {"val": 10}, success=True, warnings=[])
    assert res_clean.validation_status == "passed"
    assert res_clean.to_dict()["validation_status"] == "passed"

    # 2. Success with warnings -> passed_with_warnings
    res_warn = ComputationResult("math", "add", ["test"], {}, {"val": 10}, success=True, warnings=["Truncation warning"])
    assert res_warn.validation_status == "passed_with_warnings"
    assert res_warn.to_dict()["validation_status"] == "passed_with_warnings"

    # 3. Failure -> failed
    res_fail = ComputationResult("math", "add", ["test"], {}, {}, success=False, error_message="Fatal error")
    assert res_fail.validation_status == "failed"
    assert res_fail.to_dict()["validation_status"] == "failed"

def test_formatter_validation_status_explicit_override():
    res = ComputationResult("math", "add", ["test"], {}, {}, validation_status="VERIFIED")
    assert res.validation_status == "VERIFIED"
    assert res.to_dict()["validation_status"] == "VERIFIED"

def test_formatter_canonical_schema_fields():
    res = ComputationResult(
        computation_type="physics",
        method="ballistics",
        modules_used=["scipy"],
        inputs={"v0": 20},
        results={"range": 40.8},
        units="m",
        confidence=0.98,
        metadata={"simulation_engine": "rk45"}
    )
    assert res.units == "m"
    assert res.confidence == 0.98
    assert res.metadata == {"simulation_engine": "rk45"}
    d = res.to_dict()
    assert d["units"] == "m"
    assert d["confidence"] == 0.98
    assert d["metadata"] == {"simulation_engine": "rk45"}

def test_formatter_confidence_bounds_and_rejections():
    # Valid bounds
    assert ComputationResult("test", "m", [], {}, {}, confidence=0.0).confidence == 0.0
    assert ComputationResult("test", "m", [], {}, {}, confidence=1.0).confidence == 1.0

    # Negative value
    with pytest.raises(ValueError):
        ComputationResult("test", "m", [], {}, {}, confidence=-0.1)

    # Exceeding 1.0
    with pytest.raises(ValueError):
        ComputationResult("test", "m", [], {}, {}, confidence=1.05)

    # NaN / Inf / String rejection
    with pytest.raises(ValueError):
        ComputationResult("test", "m", [], {}, {}, confidence=float('nan'))
    with pytest.raises(ValueError):
        ComputationResult("test", "m", [], {}, {}, confidence=float('inf'))
    with pytest.raises(ValueError):
        ComputationResult("test", "m", [], {}, {}, confidence="0.95")

def test_formatter_sympy_precision_and_large_integers():
    import sympy as sp
    from app.computation.result_formatter import to_serializable
    # Large integer
    large_int = sp.Integer(2)**100
    ser_int = to_serializable(large_int)
    assert ser_int == 2**100
    assert isinstance(ser_int, int)

    # Exact rational
    rat = sp.Rational(1, 3)
    ser_rat = to_serializable(rat)
    assert ser_rat["_type"] == "rational"
    assert ser_rat["numerator"] == 1
    assert ser_rat["denominator"] == 3
    assert ser_rat["exact"] == "1/3"
    assert abs(ser_rat["decimal"] - 0.3333333333) < 1e-6

def test_formatter_unsupported_objects_safety():
    from app.computation.result_formatter import to_serializable
    # Custom object with to_dict()
    class CustomModel:
        def to_dict(self):
            return {"name": "Nova", "version": 2}
    ser_custom = to_serializable(CustomModel())
    assert ser_custom == {"name": "Nova", "version": 2}

    # Custom object where to_dict returns self (circular guard)
    class SelfReturningModel:
        def to_dict(self):
            return self
    ser_self = to_serializable(SelfReturningModel())
    assert ser_self["_type"] == "unsupported_object"

    # Arbitrary object without to_dict
    ser_raw = to_serializable(object())
    assert ser_raw["_type"] == "unsupported_object"
    assert ser_raw["class_name"] == "object"

def test_formatter_existing_callers_compatibility():
    # Emulate standard caller with only the 13 original positional arguments
    res = ComputationResult(
        "optimization",
        "HiGHS",
        ["scipy"],
        {"c": [1, 2]},
        {"opt": 100},
        {"slack": 0},
        ["Linear constraint"],
        [],
        1,
        15.5,
        True,
        None,
        "Custom Summary"
    )
    assert res.computation_type == "optimization"
    assert res.execution_time_ms == 15.5
    assert res.units is None
    assert res.confidence == 1.0
    assert res.validation_status == "passed"
    assert res.summary == "Custom Summary"

# --- 5. EXECUTION MANAGER & CONCURRENCY TESTS ---

def test_execution_manager_sync_execution():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2, default_timeout_sec=5.0)
    events = []
    em.register_event_listener(lambda e: events.append(e["event"]))

    res = em.run_computation("test:add", lambda x, y: x + y, 10, 20)
    assert res == 30
    time.sleep(0.05) # Give background event dispatcher a moment
    assert "TASK_DISPATCHED" in events
    assert "TASK_COMPLETED" in events
    em.shutdown(wait=True)

def test_execution_manager_timeout_enforcement():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2, default_timeout_sec=1.0)
    events = []
    em.register_event_listener(lambda e: events.append(e["event"]))

    def slow_task():
        time.sleep(0.3)
        return "done"

    with pytest.raises(TimeoutError):
        em.run_computation("test:slow", slow_task, timeout_sec=0.05)

    time.sleep(0.05)
    assert "TASK_TIMEOUT" in events
    em.shutdown(wait=False)

def test_execution_manager_validation_checks():
    from app.computation.execution_manager import ExecutionManager
    # Invalid max_workers
    with pytest.raises(ValueError):
        ExecutionManager(max_workers=0)
    with pytest.raises(ValueError):
        ExecutionManager(max_workers=-2)
    with pytest.raises(ValueError):
        ExecutionManager(max_workers="4")

    # Invalid default_timeout_sec
    with pytest.raises(ValueError):
        ExecutionManager(default_timeout_sec=0.0)
    with pytest.raises(ValueError):
        ExecutionManager(default_timeout_sec=-1.5)
    with pytest.raises(ValueError):
        ExecutionManager(default_timeout_sec=float('nan'))

    em = ExecutionManager(max_workers=2)
    # Invalid runtime timeout_sec
    with pytest.raises(ValueError):
        em.run_computation("test", lambda: 1, timeout_sec=-1.0)
    with pytest.raises(ValueError):
        em.run_computation("test", lambda: 1, timeout_sec=float('inf'))
    with pytest.raises(ValueError):
        em.run_computation("test", lambda: 1, timeout_sec=True)
    em.shutdown(wait=True)

def test_execution_manager_cache_key_differentiation_and_types():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    # 1. Math equations differentiation
    k1 = em._generate_cache_key("math:solve", {"equation": "2*x = 10"})
    k2 = em._generate_cache_key("math:solve", {"equation": "3*x = 15"})
    assert k1 != k2
    assert k1 is not None and k2 is not None

    # 2. Type distinctions: list vs tuple vs set vs frozenset
    k_list = em._generate_cache_key("test", {"v": [1, 2]})
    k_tuple = em._generate_cache_key("test", {"v": (1, 2)})
    k_set = em._generate_cache_key("test", {"v": {1, 2}})
    k_frozenset = em._generate_cache_key("test", {"v": frozenset([1, 2])})
    assert k_list != k_tuple
    assert k_list != k_set
    assert k_tuple != k_set
    assert k_set != k_frozenset

    # 3. Type distinctions: bool vs int
    k_bool = em._generate_cache_key("test", {"v": True})
    k_int = em._generate_cache_key("test", {"v": 1})
    assert k_bool != k_int

    # 4. Dictionary key types preserved (int 1 vs str "1")
    k_dict_int = em._generate_cache_key("test", {"d": {1: "hello"}})
    k_dict_str = em._generate_cache_key("test", {"d": {"1": "hello"}})
    assert k_dict_int != k_dict_str
    assert k_dict_int is not None and k_dict_str is not None

    # 5. Sets with different ordering produce identical keys
    k_set1 = em._generate_cache_key("test", {"v": {1, 2, 3}})
    k_set2 = em._generate_cache_key("test", {"v": {3, 2, 1}})
    assert k_set1 == k_set2

    em.shutdown(wait=True)

def test_execution_manager_unserializable_params_bypass_cache():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    # Circular parameter or custom object
    circular = []
    circular.append(circular)
    k_circ = em._generate_cache_key("test", {"v": circular})
    assert k_circ is None # Cleanly bypassed

    # Raw uninspectable object
    k_obj = em._generate_cache_key("test", {"v": object()})
    assert k_obj is None

    # run_computation executes without error even if use_cache=True
    res = em.run_computation("test:raw", lambda o: 42, object(), use_cache=True)
    assert res == 42
    assert len(em.cache) == 0 # Nothing cached
    em.shutdown(wait=True)

def test_execution_manager_lru_cache_eviction():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2, max_cache_size=2)

    em.run_computation("engine", lambda x: x * 10, 1, use_cache=True, cache_params={"x": 1})
    em.run_computation("engine", lambda x: x * 10, 2, use_cache=True, cache_params={"x": 2})
    assert len(em.cache) == 2

    # Access key 1 to promote it to most recently used
    em.run_computation("engine", lambda x: x * 10, 1, use_cache=True, cache_params={"x": 1})

    # Add key 3 -> key 2 should be evicted as least recently used
    em.run_computation("engine", lambda x: x * 10, 3, use_cache=True, cache_params={"x": 3})
    assert len(em.cache) == 2

    k1 = em._generate_cache_key("engine", {"x": 1})
    k2 = em._generate_cache_key("engine", {"x": 2})
    k3 = em._generate_cache_key("engine", {"x": 3})
    assert k1 in em.cache
    assert k3 in em.cache
    assert k2 not in em.cache
    em.shutdown(wait=True)

def test_execution_manager_capacity_exhaustion_fast_fail():
    from app.computation.execution_manager import ExecutionManager
    # 2 workers
    em = ExecutionManager(max_workers=2)

    def hung_task():
        time.sleep(1.0)
        return "hung"

    # Fill both worker slots with timed out tasks
    with pytest.raises(TimeoutError):
        em.run_computation("hung1", hung_task, timeout_sec=0.03)
    with pytest.raises(TimeoutError):
        em.run_computation("hung2", hung_task, timeout_sec=0.03)

    # Both workers are currently occupied by unfinished timed-out tasks
    # Next task must fast-fail with RuntimeError immediately
    with pytest.raises(RuntimeError) as exc_info:
        em.run_computation("new_task", lambda: "fast_fail", timeout_sec=1.0)
    assert "worker pool exhausted" in str(exc_info.value)

    em.shutdown(wait=False)

def test_execution_manager_async_listeners_and_isolation():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)
    received = []

    def failing_listener(payload):
        raise RuntimeError("Listener exploded!")

    def good_listener(payload):
        received.append(payload["event"])

    em.register_event_listener(failing_listener)
    em.register_event_listener(good_listener)

    em.emit_event("TEST_EVENT", {"data": 123})
    time.sleep(0.05)

    assert "TEST_EVENT" in received
    em.unregister_event_listener(good_listener)
    em.unregister_event_listener(failing_listener)
    em.shutdown(wait=True)

def test_execution_manager_idempotent_shutdown():
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    # Repeated shutdowns are safe
    assert em.shutdown(wait=True) is True
    assert em.shutdown(wait=True) is True

    # New computations after shutdown are rejected
    with pytest.raises(RuntimeError) as exc_info:
        em.run_computation("test", lambda: 1)
    assert "shut down" in str(exc_info.value)

def test_execution_manager_queue_saturation_drop_oldest():
    import threading
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    pause_gate = threading.Event()
    received = []

    def blocking_listener(payload):
        if payload["event"] == "GATE":
            pause_gate.wait(timeout=5.0)
        else:
            received.append(payload["details"].get("idx"))

    em.register_event_listener(blocking_listener)

    # 1. Dispatch gate event to pause consumer
    em.emit_event("GATE")

    # 2. Flood the queue with 1100 events (exceeding bounded maxsize 1024)
    total_events = 1100
    for i in range(total_events):
        em.emit_event("FLOOD", {"idx": i})

    assert em._event_queue.full()

    # 3. Release gate and drain queue deterministically
    pause_gate.set()
    em._event_queue.join()

    # The newest event (1099) must be preserved
    assert 1099 in received
    # The earliest flood event (0) must have been dropped by drop-oldest policy
    assert 0 not in received

    em.shutdown(wait=True)

def test_execution_manager_shutdown_under_queue_saturation():
    import threading
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    pause_gate = threading.Event()
    em.register_event_listener(lambda payload: pause_gate.wait(timeout=5.0) if payload["event"] == "GATE" else None)

    # 1. Dispatch gate event to hold dispatcher
    em.emit_event("GATE")

    # 2. Flood queue to full capacity (1024 events)
    for i in range(1024):
        em.emit_event("FILLER", {"i": i})

    assert em._event_queue.full()

    # 3. Release gate so pending items and sentinel can drain
    pause_gate.set()

    # 4. Shutdown while saturated: must drop an item to insert sentinel and join cleanly
    terminated = em.shutdown(wait=True, timeout=5.0)

    # Verified actual dispatcher termination
    assert terminated is True
    assert not em._dispatcher_thread.is_alive()

def test_execution_manager_shutdown_wait_false_then_wait_true():
    import threading
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    # Non-blocking shutdown initiates termination
    em.shutdown(wait=False)

    # Subsequent blocking shutdown must wait and confirm dispatcher termination
    terminated = em.shutdown(wait=True, timeout=5.0)
    assert terminated is True
    assert not em._dispatcher_thread.is_alive()

def test_execution_manager_concurrent_emission_and_shutdown():
    import threading
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=4)

    barrier = threading.Barrier(5)  # 4 emitter threads + 1 controller thread

    def emitter():
        barrier.wait()
        for i in range(100):
            em.emit_event("CONCURRENT_EVENT", {"i": i})

    threads = [threading.Thread(target=emitter) for _ in range(4)]
    for t in threads:
        t.start()

    barrier.wait()
    # Trigger shutdown while threads are concurrently emitting
    terminated = em.shutdown(wait=True, timeout=5.0)

    for t in threads:
        t.join(timeout=2.0)

    assert terminated is True
    assert not em._dispatcher_thread.is_alive()
    # Verified queue drained without orphaned unfinished tasks
    assert em._event_queue.unfinished_tasks == 0

def test_execution_manager_self_referential_numpy_array():
    import numpy as np
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    # Construct self-referential numpy object array
    arr = np.empty(1, dtype=object)
    arr[0] = arr

    # Cache key generation must detect cycle, return None, and avoid RecursionError
    key = em._generate_cache_key("test", {"arr": arr})
    assert key is None

    # Computation executes cleanly with caching safely bypassed
    res = em.run_computation("test", lambda x: "success", arr, use_cache=True)
    assert res == "success"
    assert len(em.cache) == 0

    em.shutdown(wait=True)







def test_execution_manager_repeated_shutdown_with_blocked_computation():
    import threading
    from app.computation.execution_manager import ExecutionManager
    em = ExecutionManager(max_workers=2)

    computation_gate = threading.Event()
    task_started = threading.Event()

    def blocked_task():
        task_started.set()
        computation_gate.wait(timeout=10.0)
        return "unblocked"

    # 1. Start a computation that blocks on a threading.Event
    comp_thread = threading.Thread(
        target=lambda: em.run_computation("test:block", blocked_task, timeout_sec=10.0)
    )
    comp_thread.start()
    assert task_started.wait(timeout=5.0) is True

    # 2. Call shutdown(wait=False)
    em.shutdown(wait=False)

    # 3. Start a separate thread that calls shutdown(wait=True)
    shutdown_result = []
    shutdown_thread = threading.Thread(
        target=lambda: shutdown_result.append(em.shutdown(wait=True, timeout=5.0))
    )
    shutdown_thread.start()

    # 4. Verify that the second shutdown call has not completed while computation is still blocked
    shutdown_thread.join(timeout=0.1)
    assert shutdown_thread.is_alive() is True
    assert comp_thread.is_alive() is True

    # 5. Release the computation
    computation_gate.set()

    # 6. Verify that the second shutdown call completes and the worker has terminated
    shutdown_thread.join(timeout=5.0)
    comp_thread.join(timeout=5.0)

    assert not shutdown_thread.is_alive()
    assert not comp_thread.is_alive()
    assert len(shutdown_result) == 1 and shutdown_result[0] is True
    assert not em._dispatcher_thread.is_alive()


# --- 6. COMPUTATIONAL PLANNER & ORCHESTRATOR REPAIR REGRESSION TESTS ---

def test_planner_normal_distribution_routes_correctly():
    res = aci_orchestrator.execute("calculate normal distribution with mean 10 and std 2")
    assert res.success is True
    assert "Distribution" in res.method
    assert "Bayesian" not in res.method
    assert res.results["mean"] == 10.0
    assert res.results["standard_deviation"] == 2.0

def test_planner_hypothesis_test_routes_and_preserves_sample_data():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = aci_orchestrator.execute("run hypothesis test on sample data", sample_data=data, hypothesized_mean=2.0)
    assert res.success is True
    assert "Hypothesis Testing" in res.method
    assert res.results["sample_size"] == 5
    assert res.results["sample_mean"] == 3.0
    assert res.results["hypothesized_mean"] == 2.0

def test_planner_harmonic_oscillator_routes_and_preserves_parameters():
    res = aci_orchestrator.execute(
        "simulate a damped harmonic oscillator",
        spring_constant=50.0,
        damping_coefficient=2.0,
        initial_displacement=0.5
    )
    assert res.success is True
    assert "Harmonic Dynamics" in res.method
    assert res.inputs["spring_k"] == 50.0
    assert res.inputs["damping_c"] == 2.0
    assert res.inputs["initial_x"] == 0.5

def test_planner_network_centrality_routes_correctly():
    nodes = ["A", "B", "C"]
    edges = [["A", "B"], ["B", "C"]]
    res = aci_orchestrator.execute("analyze network centrality and top hubs", nodes=nodes, edges=edges)
    assert res.success is True
    assert "Graph Centrality" in res.method
    assert res.results["node_count"] == 3
    assert res.results["edge_count"] == 2

def test_planner_linear_system_preserves_matrix_and_vector():
    res = aci_orchestrator.execute("solve linear system", matrix_a=[[2, 1], [1, 3]], vector_b=[8, 14])
    assert res.success is True
    assert "Linear Algebra System" in res.method
    assert res.results["solution"] == [2.0, 4.0]

def test_planner_definite_integration_preserves_limits():
    res = aci_orchestrator.execute("integrate 3*x**2", lower_limit=0.0, upper_limit=2.0)
    assert res.success is True
    assert "Integration" in res.method
    assert abs(res.results["numerical_value"] - 8.0) < 1e-6

def test_planner_explicit_domain_and_operation_override_keywords():
    res = aci_orchestrator.execute("graph of velocity", explicit_domain="physics_simulation", explicit_operation="projectile_motion")
    assert res.success is True
    assert res.computation_type == "physics_simulation"
    assert "Ballistic Dynamics" in res.method

def test_planner_safe_handling_of_unsupported_and_empty_prompts():
    res_chat = aci_orchestrator.execute("hello, how are you today?")
    assert res_chat.success is False
    assert res_chat.computation_type == "unsupported"
    assert "No computational intent" in res_chat.error_message

    res_empty = aci_orchestrator.execute("   ")
    assert res_empty.success is False
    assert "cannot be empty" in res_empty.error_message

    res_nonstr = aci_orchestrator.execute(12345)
    assert res_nonstr.success is False
    assert "must be a string" in res_nonstr.error_message

def test_planner_existing_routes_preserved():
    res_proj = aci_orchestrator.execute("simulate projectile trajectory with angle 45")
    assert res_proj.success is True
    assert "Ballistic Dynamics" in res_proj.method

    res_path = aci_orchestrator.execute(
        "find shortest path from A to C",
        nodes=["A", "B", "C"],
        edges=[["A", "B", 1.0], ["B", "C", 2.0]],
        source="A",
        target="C"
    )
    assert res_path.success is True
    assert "Dijkstra" in res_path.method
    assert res_path.results["optimal_path"] == ["A", "B", "C"]

    res_bayes = aci_orchestrator.execute("calculate bayesian update", prior=0.01, likelihood=0.9, false_positive_rate=0.05)
    assert res_bayes.success is True
    assert "Bayesian" in res_bayes.method

def test_planner_differential_equations_route_to_mathematics():
    res = aci_orchestrator.execute("solve differential equation 2*x + 10 = 20")
    assert res.success is True
    assert res.computation_type == "mathematics"
    assert res.results["solutions"] == ["5"]

def test_planner_invalid_domain_operation_combination_rejected():
    res = aci_orchestrator.execute("test", explicit_domain="probability", explicit_operation="projectile_motion")
    assert res.success is False
    assert "Invalid operation 'projectile_motion' for domain 'probability'" in res.error_message

def test_planner_missing_handler_raises_without_silent_fallback():
    res = aci_orchestrator.execute("test", explicit_domain="mathematics", explicit_operation="non_existent_solver")
    assert res.success is False
    assert "Invalid operation 'non_existent_solver' for domain 'mathematics'" in res.error_message


# --- 7. PLANNER REQUIRED PARAMETER VALIDATION REGRESSION TESTS ---

def test_planner_validation_shortest_path_missing_and_invalid():
    # 1. Missing source
    res1 = aci_orchestrator.execute("find shortest path", target="C", edges=[["A", "B", 1], ["B", "C", 2]])
    assert res1.success is False
    assert "Missing required parameter 'source'" in res1.error_message

    # 2. Missing target
    res2 = aci_orchestrator.execute("find shortest path", source="A", edges=[["A", "B", 1], ["B", "C", 2]])
    assert res2.success is False
    assert "Missing required parameter 'target'" in res2.error_message

    # 3. Missing graph (edges)
    res3 = aci_orchestrator.execute("find shortest path", source="A", target="C")
    assert res3.success is False
    assert "usable graph requires a non-empty collection of edges" in res3.error_message

    # 4. Empty graph edges
    res4 = aci_orchestrator.execute("find shortest path", source="A", target="C", edges=[])
    assert res4.success is False
    assert "usable graph requires a non-empty collection of edges" in res4.error_message

    # 5. Source not in graph
    res5 = aci_orchestrator.execute("find shortest path", source="Z", target="C", edges=[["A", "B", 1], ["B", "C", 2]])
    assert res5.success is False
    assert "source node 'Z' does not exist in the provided graph" in res5.error_message

    # 6. Valid shortest path request succeeds
    res_valid = aci_orchestrator.execute(
        "find shortest path",
        source="A",
        target="C",
        edges=[["A", "B", 1.0], ["B", "C", 2.0]]
    )
    assert res_valid.success is True
    assert res_valid.results["optimal_path"] == ["A", "B", "C"]


def test_planner_validation_solve_linear_system_missing_and_invalid():
    # 1. Missing matrix_a
    res1 = aci_orchestrator.execute("solve linear system", vector_b=[1.0, 2.0])
    assert res1.success is False
    assert "Missing required parameter 'matrix_a'" in res1.error_message

    # 2. Missing vector_b
    res2 = aci_orchestrator.execute("solve linear system", matrix_a=[[1.0, 2.0], [3.0, 4.0]])
    assert res2.success is False
    assert "Missing required parameter 'vector_b'" in res2.error_message

    # 3. Non-square matrix_a
    res3 = aci_orchestrator.execute("solve linear system", matrix_a=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], vector_b=[1.0, 2.0])
    assert res3.success is False
    assert "must be a square 2D matrix" in res3.error_message

    # 4. Dimension mismatch
    res4 = aci_orchestrator.execute("solve linear system", matrix_a=[[1.0, 2.0], [3.0, 4.0]], vector_b=[1.0, 2.0, 3.0])
    assert res4.success is False
    assert "Dimension mismatch" in res4.error_message

    # 5. Non-numeric matrix_a
    res5 = aci_orchestrator.execute("solve linear system", matrix_a=[[1.0, "abc"], [3.0, 4.0]], vector_b=[1.0, 2.0])
    assert res5.success is False
    assert "not a valid number" in res5.error_message

    # 6. Valid solve linear system succeeds
    res_valid = aci_orchestrator.execute("solve linear system", matrix_a=[[2.0, 1.0], [1.0, 3.0]], vector_b=[8.0, 14.0])
    assert res_valid.success is True
    assert res_valid.results["solution"] == [2.0, 4.0]


def test_planner_validation_hypothesis_test_missing_and_invalid():
    # 1. Missing sample_data
    res1 = aci_orchestrator.execute("run hypothesis test")
    assert res1.success is False
    assert "Missing required parameter 'sample_data'" in res1.error_message

    # 2. Empty sample_data
    res2 = aci_orchestrator.execute("run hypothesis test", sample_data=[])
    assert res2.success is False
    assert "requires at least 3 valid numeric values, got 0" in res2.error_message

    # 3. Fewer than 3 values
    res3 = aci_orchestrator.execute("run hypothesis test", sample_data=[10.0, 20.0])
    assert res3.success is False
    assert "requires at least 3 valid numeric values, got 2" in res3.error_message

    # 4. Non-numeric values in sample_data
    res4 = aci_orchestrator.execute("run hypothesis test", sample_data=[10.0, "bad", 30.0])
    assert res4.success is False
    assert "not a valid number" in res4.error_message

    # 5. Valid hypothesis test succeeds
    res_valid = aci_orchestrator.execute("run hypothesis test", sample_data=[10.0, 11.0, 12.0, 10.5], hypothesized_mean=10.0)
    assert res_valid.success is True
    assert res_valid.results["sample_size"] == 4


def test_planner_validation_linear_programming_missing_and_invalid():
    # 1. Missing objective
    res1 = aci_orchestrator.execute(
        "optimize linear programming",
        lhs_ineq=[[2.0, 1.0]],
        rhs_ineq=[100.0]
    )
    assert res1.success is False
    assert "Missing required parameter 'objective'" in res1.error_message

    # 2. Missing constraint inputs (neither ineq nor eq)
    res2 = aci_orchestrator.execute(
        "optimize linear programming",
        objective=[-3.0, -2.0]
    )
    assert res2.success is False
    assert "Missing required constraint inputs" in res2.error_message

    # 3. Incomplete inequality constraints (lhs without rhs)
    res3 = aci_orchestrator.execute(
        "optimize linear programming",
        objective=[-3.0, -2.0],
        lhs_ineq=[[2.0, 1.0]]
    )
    assert res3.success is False
    assert "Incomplete inequality constraints" in res3.error_message
    assert "missing 'rhs_ineq'" in res3.error_message

    # 4. Incomplete inequality constraints (rhs without lhs)
    res4 = aci_orchestrator.execute(
        "optimize linear programming",
        objective=[-3.0, -2.0],
        rhs_ineq=[100.0]
    )
    assert res4.success is False
    assert "Incomplete inequality constraints" in res4.error_message
    assert "missing 'lhs_ineq'" in res4.error_message

    # 5. Dimension mismatch (lhs columns != objective dimension)
    res5 = aci_orchestrator.execute(
        "optimize linear programming",
        objective=[-3.0, -2.0],
        lhs_ineq=[[2.0, 1.0, 4.0]],
        rhs_ineq=[100.0]
    )
    assert res5.success is False
    assert "Dimension mismatch" in res5.error_message

    # 6. Valid linear programming succeeds
    res_valid = aci_orchestrator.execute(
        "optimize linear programming",
        objective=[-3.0, -2.0],
        lhs_ineq=[[2.0, 1.0], [1.0, 1.0]],
        rhs_ineq=[100.0, 80.0],
        minimize=True
    )
    assert res_valid.success is True
    assert res_valid.results["optimal_decision_variables"] == [20.0, 60.0]


def test_planner_validation_trend_regression_missing_and_invalid():
    # 1. Missing data_points
    res1 = aci_orchestrator.execute("forecast future trends")
    assert res1.success is False
    assert "Missing required parameter 'data_points'" in res1.error_message

    # 2. Fewer than 3 data points
    res2 = aci_orchestrator.execute("forecast future trends", data_points=[10.0, 20.0])
    assert res2.success is False
    assert "model order 1 requires at least 3 data points, got 2" in res2.error_message

    # 3. Non-numeric data points
    res3 = aci_orchestrator.execute("forecast future trends", data_points=[10.0, "invalid", 30.0])
    assert res3.success is False
    assert "not a valid number" in res3.error_message

    # 4. Valid trend regression succeeds
    res_valid = aci_orchestrator.execute("forecast future trends", data_points=[10.0, 20.0, 30.0, 40.0, 50.0], periods=2)
    assert res_valid.success is True
    assert res_valid.results["r_squared_fit"] > 0.99


def test_planner_direct_plan_raises_parameter_validation_error():
    # Direct computational_planner.plan calls raise ParameterValidationError (which is also ValueError)
    with pytest.raises(ParameterValidationError) as exc:
        computational_planner.plan("solve linear system")
    assert "Missing required parameter 'matrix_a'" in str(exc.value)

    with pytest.raises(ParameterValidationError) as exc:
        computational_planner.plan("run hypothesis test")
    assert "Missing required parameter 'sample_data'" in str(exc.value)

    with pytest.raises(ParameterValidationError) as exc:
        computational_planner.plan("find shortest path")
    assert "Missing required parameter 'source'" in str(exc.value)

    with pytest.raises(ParameterValidationError) as exc:
        computational_planner.plan("optimize linear programming")
    assert "Missing required parameter 'objective'" in str(exc.value)

    with pytest.raises(ParameterValidationError) as exc:
        computational_planner.plan("forecast future trends")
    assert "Missing required parameter 'data_points'" in str(exc.value)


def test_forecasting_parameter_validation_strict_integers():
    data = [10.0, 20.0, 30.0, 40.0]

    # Fractional periods & model_order
    res_p_float = aci_orchestrator.execute("forecast", data_points=data, periods=1.5)
    assert res_p_float.success is False
    assert "periods must be a positive integer" in res_p_float.error_message

    res_o_float = aci_orchestrator.execute("forecast", data_points=data, model_order=1.5)
    assert res_o_float.success is False
    assert "model_order must be an integer" in res_o_float.error_message

    res_ord_float = aci_orchestrator.execute("forecast", data_points=data, order=2.5)
    assert res_ord_float.success is False
    assert "order must be an integer" in res_ord_float.error_message

    # Boolean values (reject booleans masquerading as integers)
    res_p_bool = aci_orchestrator.execute("forecast", data_points=data, periods=True)
    assert res_p_bool.success is False
    assert "periods must be a positive integer" in res_p_bool.error_message

    res_o_bool = aci_orchestrator.execute("forecast", data_points=data, model_order=True)
    assert res_o_bool.success is False
    assert "model_order must be an integer" in res_o_bool.error_message

    # String values
    res_p_str = aci_orchestrator.execute("forecast", data_points=data, periods="5")
    assert res_p_str.success is False
    assert "periods must be a positive integer" in res_p_str.error_message

    res_o_str = aci_orchestrator.execute("forecast", data_points=data, order="2")
    assert res_o_str.success is False
    assert "order must be an integer" in res_o_str.error_message

    # Zero and negative values
    res_p_zero = aci_orchestrator.execute("forecast", data_points=data, periods=0)
    assert res_p_zero.success is False
    assert "periods must be a positive integer" in res_p_zero.error_message

    res_p_neg = aci_orchestrator.execute("forecast", data_points=data, periods=-3)
    assert res_p_neg.success is False
    assert "periods must be a positive integer" in res_p_neg.error_message

    res_o_zero = aci_orchestrator.execute("forecast", data_points=data, model_order=0)
    assert res_o_zero.success is False
    assert "supported range [1, 3]" in res_o_zero.error_message

    res_o_neg = aci_orchestrator.execute("forecast", data_points=data, order=-1)
    assert res_o_neg.success is False
    assert "supported range [1, 3]" in res_o_neg.error_message

    res_o_high = aci_orchestrator.execute("forecast", data_points=data, model_order=4)
    assert res_o_high.success is False
    assert "supported range [1, 3]" in res_o_high.error_message


def test_forecasting_minimum_data_points_per_model_order():
    # Order 1: min 3 points (one fewer = 2)
    res_o1_fewer = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0], model_order=1)
    assert res_o1_fewer.success is False
    assert "model order 1 requires at least 3 data points, got 2" in res_o1_fewer.error_message

    res_o1_min = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0, 30.0], model_order=1)
    assert res_o1_min.success is True
    assert res_o1_min.results["polynomial_order"] == 1
    assert res_o1_min.results["historical_points"] == 3

    # Order 2: min 3 points (one fewer = 2)
    res_o2_fewer = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0], model_order=2)
    assert res_o2_fewer.success is False
    assert "model order 2 requires at least 3 data points, got 2" in res_o2_fewer.error_message

    res_o2_min = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0, 35.0], model_order=2)
    assert res_o2_min.success is True
    assert res_o2_min.results["polynomial_order"] == 2
    assert res_o2_min.results["historical_points"] == 3

    # Order 3: min 4 points (one fewer = 3)
    res_o3_fewer = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0, 30.0], model_order=3)
    assert res_o3_fewer.success is False
    assert "model order 3 requires at least 4 data points, got 3" in res_o3_fewer.error_message

    res_o3_min = aci_orchestrator.execute("forecast", data_points=[10.0, 20.0, 30.0, 45.0], model_order=3)
    assert res_o3_min.success is True
    assert res_o3_min.results["polynomial_order"] == 3
    assert res_o3_min.results["historical_points"] == 4
