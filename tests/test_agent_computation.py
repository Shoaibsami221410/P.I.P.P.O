"""
Tests for NOVA Agent Integration with Advanced Computational Intelligence (ACI).
Validates execute_computation tool, routing overrides, parameter precedence,
structured JSON output, and error preservation.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from app.agents.agent import execute_computation, NovaAgent

REQUIRED_FIELDS = [
    "success",
    "computation_type",
    "method",
    "inputs",
    "results",
    "uncertainty",
    "warnings",
    "assumptions",
    "validation_status",
    "execution_time_ms",
    "error_message",
    "summary"
]


def test_agent_computation_explicit_domain_reaches_orchestrator():
    # 'graph of velocity' with explicit physics_simulation domain must not be hijacked by network_analysis
    raw_res = execute_computation(
        task_description="graph of velocity",
        domain="physics_simulation",
        operation="projectile_motion"
    )
    assert isinstance(raw_res, str)
    payload = json.loads(raw_res)

    assert payload["success"] is True
    assert payload["computation_type"] == "physics_simulation"
    assert "Ballistic Dynamics" in payload["method"]
    assert "horizontal_range_meters" in payload["results"]


def test_agent_computation_explicit_operation_reaches_orchestrator():
    # Explicit differentiation
    raw_res = execute_computation(
        task_description="5*x**3 + 2*x",
        domain="mathematics",
        operation="differentiate"
    )
    payload = json.loads(raw_res)

    assert payload["success"] is True
    assert payload["computation_type"] == "mathematics"
    assert "15*x**2 + 2" in str(payload["results"]["derivative"])


def test_agent_computation_nested_parameters_preserved():
    # Nested arrays and matrices passed in parameters dictionary
    matrix_a = [[2.0, 1.0], [1.0, 3.0]]
    vector_b = [8.0, 14.0]

    raw_res = execute_computation(
        task_description="solve linear system",
        domain="mathematics",
        operation="solve_linear_system",
        parameters={"matrix_a": matrix_a, "vector_b": vector_b}
    )
    payload = json.loads(raw_res)

    assert payload["success"] is True
    assert payload["inputs"]["matrix_a"] == matrix_a
    assert payload["inputs"]["vector_b"] == vector_b
    assert payload["results"]["solution"] == [2.0, 4.0]


def test_agent_computation_duplicate_parameter_precedence():
    # Direct kwargs must deterministically override duplicate keys in parameters dict
    matrix_a = [[2.0, 1.0], [1.0, 3.0]]
    stale_vector_b = [0.0, 0.0]
    actual_vector_b = [8.0, 14.0]

    raw_res = execute_computation(
        task_description="solve linear system",
        domain="mathematics",
        operation="solve_linear_system",
        parameters={"matrix_a": matrix_a, "vector_b": stale_vector_b},
        vector_b=actual_vector_b
    )
    payload = json.loads(raw_res)

    assert payload["success"] is True
    assert payload["inputs"]["vector_b"] == actual_vector_b
    assert payload["results"]["solution"] == [2.0, 4.0]


def test_agent_computation_routing_precedence_across_all_three_locations():
    # --- Case 1: Conflicting values in all three locations ---
    # Location 1 (top-level): physics_simulation / projectile_motion
    # Location 2 (explicit_* in kwargs): probability / analyze_distribution
    # Location 3 (parameters dict): network_analysis / shortest_path
    raw_res_1 = execute_computation(
        task_description="simulate physics projectile",
        domain="physics_simulation",
        operation="projectile_motion",
        explicit_domain="probability",
        explicit_operation="analyze_distribution",
        parameters={
            "domain": "network_analysis",
            "operation": "shortest_path",
            "explicit_domain": "forecasting",
            "explicit_operation": "trend_regression",
            "initial_velocity": 25.0
        }
    )
    payload_1 = json.loads(raw_res_1)
    assert payload_1["success"] is True
    # Top-level domain and operation MUST win
    assert payload_1["computation_type"] == "physics_simulation"
    assert "Ballistic Dynamics" in payload_1["method"]
    assert payload_1["results"]["launch_velocity_mps"] == 25.0

    # Ensure NO routing-only keys leaked into engine computation parameters
    for routing_key in ("domain", "explicit_domain", "operation", "explicit_operation", "task_description"):
        assert routing_key not in payload_1["inputs"], f"Routing key '{routing_key}' leaked into inputs!"

    # --- Case 2: Top-level omitted; explicit_* in kwargs conflicts with parameters dict ---
    # Location 2 (explicit_* in kwargs): physics_simulation / projectile_motion
    # Location 3 (parameters dict): network_analysis / shortest_path
    raw_res_2 = execute_computation(
        task_description="simulate projectile motion",
        domain=None,
        operation=None,
        explicit_domain="physics_simulation",
        explicit_operation="projectile_motion",
        parameters={
            "domain": "network_analysis",
            "operation": "shortest_path",
            "initial_velocity": 30.0
        }
    )
    payload_2 = json.loads(raw_res_2)
    assert payload_2["success"] is True
    # explicit_* in kwargs MUST win over parameters dict
    assert payload_2["computation_type"] == "physics_simulation"
    assert "Ballistic Dynamics" in payload_2["method"]
    assert payload_2["results"]["launch_velocity_mps"] == 30.0
    for routing_key in ("domain", "explicit_domain", "operation", "explicit_operation", "task_description"):
        assert routing_key not in payload_2["inputs"]

    # --- Case 3: Both top-level and explicit kwargs omitted; parameters dict values used ---
    raw_res_3 = execute_computation(
        task_description="simulate projectile motion",
        domain=None,
        operation=None,
        parameters={
            "domain": "physics_simulation",
            "operation": "projectile_motion",
            "initial_velocity": 35.0
        }
    )
    payload_3 = json.loads(raw_res_3)
    assert payload_3["success"] is True
    assert payload_3["computation_type"] == "physics_simulation"
    assert payload_3["results"]["launch_velocity_mps"] == 35.0
    for routing_key in ("domain", "explicit_domain", "operation", "explicit_operation", "task_description"):
        assert routing_key not in payload_3["inputs"]


def test_agent_computation_successful_result_structure():
    raw_res = execute_computation(
        task_description="calculate normal distribution with mean 10 and std 2",
        domain="probability",
        operation="analyze_distribution"
    )
    payload = json.loads(raw_res)

    # Check all 12 required fields
    for field in REQUIRED_FIELDS:
        assert field in payload, f"Missing required field: {field}"

    assert payload["success"] is True
    assert payload["validation_status"] in ("passed", "passed_with_warnings")
    assert payload["error_message"] is None
    assert payload["results"]["mean"] == 10.0
    assert payload["results"]["standard_deviation"] == 2.0
    assert isinstance(payload["execution_time_ms"], (int, float))
    assert len(payload["summary"]) > 0


def test_agent_computation_failed_result_preserves_error():
    # Missing required matrix_a and vector_b
    raw_res = execute_computation(
        task_description="solve linear system",
        domain="mathematics",
        operation="solve_linear_system"
    )
    payload = json.loads(raw_res)

    for field in REQUIRED_FIELDS:
        assert field in payload, f"Missing required field in error payload: {field}"

    assert payload["success"] is False
    assert payload["validation_status"] == "failed"
    assert "Missing required parameter 'matrix_a'" in payload["error_message"]
    assert payload["results"] == {}


def test_agent_computation_returns_valid_json_string():
    raw_res = execute_computation(
        task_description="find shortest path",
        domain="network_analysis",
        operation="shortest_path",
        parameters={
            "source": "A",
            "target": "C",
            "edges": [["A", "B", 1.0], ["B", "C", 2.0]]
        }
    )
    assert isinstance(raw_res, str)
    # Must parse cleanly without JSONDecodeError
    parsed = json.loads(raw_res)
    assert isinstance(parsed, dict)
    assert parsed["results"]["optimal_path"] == ["A", "B", "C"]


def test_nova_agent_tool_registration_and_execution():
    with patch("app.agents.agent.get_llm_provider"), \
         patch("app.agents.agent.EmotionRecognizer"), \
         patch("app.agents.agent.MemoryManager"), \
         patch.object(NovaAgent, "_fetch_location", return_value="Test City"), \
         patch.object(NovaAgent, "_fetch_prayer_times", return_value=""):
        agent = NovaAgent()

        assert "execute_computation" in agent.tool_funcs
        tool_fn = agent.tool_funcs["execute_computation"]

        # Call via registered tool function
        raw_res = tool_fn(
            task_description="integrate 3*x**2",
            lower_limit=0.0,
            upper_limit=2.0
        )
        payload = json.loads(raw_res)

        assert payload["success"] is True
        assert abs(payload["results"]["numerical_value"] - 8.0) < 1e-5

        # Verify other tools remain registered
        for tool_name in ["get_weather", "play_youtube_video", "calculate_math", "search_web"]:
            assert tool_name in agent.tool_funcs


def test_agent_computation_uncertainty_and_assumptions_preserved():
    # 1. Monte Carlo stochastic simulation produces explicit uncertainty and model assumptions
    raw_res_mc = execute_computation(
        task_description="simulate stock growth",
        domain="monte_carlo",
        operation="stochastic_simulation",
        initial_value=1000.0,
        expected_rate=0.08,
        volatility=0.15,
        periods=3,
        iterations=500
    )
    payload_mc = json.loads(raw_res_mc)
    assert payload_mc["success"] is True

    # Explicitly verify uncertainty metrics structure
    assert isinstance(payload_mc["uncertainty"], dict)
    assert "confidence_interval_95" in payload_mc["uncertainty"]
    assert "max_drawdown_risk_var95" in payload_mc["uncertainty"]
    assert "tail_risk_cvar" in payload_mc["uncertainty"]
    assert len(payload_mc["uncertainty"]["confidence_interval_95"]) == 2

    # Explicitly verify model assumptions list
    assert isinstance(payload_mc["assumptions"], list)
    assert len(payload_mc["assumptions"]) > 0
    assert any("normally distributed" in str(a).lower() for a in payload_mc["assumptions"])

    # 2. Physics simulation produces physical assumptions
    raw_res_phys = execute_computation(
        task_description="simulate ballistic projectile",
        domain="physics_simulation",
        operation="projectile_motion",
        initial_velocity=20.0,
        launch_angle_deg=45.0
    )
    payload_phys = json.loads(raw_res_phys)
    assert payload_phys["success"] is True
    assert isinstance(payload_phys["assumptions"], list)
    assert len(payload_phys["assumptions"]) > 0
    assert any("gravitational acceleration" in str(a).lower() for a in payload_phys["assumptions"])

    # 3. Forecasting produces statistical uncertainty metrics
    raw_res_fore = execute_computation(
        task_description="forecast trend regression",
        domain="forecasting",
        operation="trend_regression",
        data_points=[10.0, 20.0, 30.0, 40.0, 50.0],
        periods=2
    )
    payload_fore = json.loads(raw_res_fore)
    assert payload_fore["success"] is True
    assert isinstance(payload_fore["uncertainty"], dict)
    assert "r_squared_confidence" in payload_fore["uncertainty"]
    assert "standard_error_margin" in payload_fore["uncertainty"]
    assert payload_fore["uncertainty"]["r_squared_confidence"] > 0.95


def test_agent_computation_never_converts_failure_to_success():
    # Invalid domain and operation combination
    raw_res = execute_computation(
        task_description="test",
        domain="probability",
        operation="projectile_motion"
    )
    payload = json.loads(raw_res)

    assert payload["success"] is False
    assert payload["validation_status"] == "failed"
    assert "Invalid operation 'projectile_motion' for domain 'probability'" in payload["error_message"]
    assert payload["results"] == {}


def test_agent_computation_llm_provider_simulation_compatibility():
    # Simulates the exact way OpenAIProvider / GeminiProvider invoke tools
    # json.loads(tool_call.function.arguments) -> filtered_args -> target_fn(**filtered_args)
    tool_args = {
        "task_description": "calculate derivative of sin(x)",
        "domain": "mathematics",
        "operation": "differentiate"
    }

    raw_tool_result = execute_computation(**tool_args)
    assert isinstance(raw_tool_result, str)

    parsed = json.loads(raw_tool_result)
    assert parsed["success"] is True
    assert "cos(x)" in str(parsed["results"]["derivative"])

