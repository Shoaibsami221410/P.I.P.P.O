"""
Autonomous Computational Orchestrator (ACI Brain) for NOVA AI PET.
Coordinates planning, engine dispatch, validation, execution monitoring,
and result formatting.
"""

import time
from typing import Any, Dict, Optional
from app.core.logging import logger
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult
from app.computation.execution_manager import execution_manager
from app.computation.planner import computational_planner

class ComputationalOrchestrator:
    """
    Central brain for ACI. Analyzes incoming tasks, determines whether computation
    is required, selects mathematical models, dispatches engines, and verifies outputs.
    """

    def __init__(self):
        self.planner = computational_planner
        self.validator = ComputationValidator
        self.execution_manager = execution_manager
        self.engines: Dict[str, Any] = {}

    def register_engine(self, domain: str, engine_instance: Any):
        """
        Registers a specialized computational engine (mathematics, simulation, etc.).
        """
        self.engines[domain] = engine_instance
        logger.info(f"[ACI Orchestrator] Registered engine for domain: '{domain}'")

    def execute(
        self,
        task_description: str,
        explicit_operation: Optional[str] = None,
        explicit_domain: Optional[str] = None,
        **kwargs
    ) -> ComputationResult:
        """
        End-to-end autonomous computational pipeline.
        """
        start_time = time.time()
        self.execution_manager.emit_event("COMPUTATION_INITIALIZED", {"task": task_description})

        try:
            # 1. PLAN
            self.execution_manager.emit_event("ANALYZING_INPUT_VARIABLES", {"task": task_description})
            plan = self.planner.plan(
                task_description,
                explicit_operation=explicit_operation,
                explicit_domain=explicit_domain,
                **kwargs
            )
            domain = plan.domain
            operation = plan.operation

            # Handle non-computational or unsupported requests
            if domain == "unsupported":
                duration_ms = (time.time() - start_time) * 1000
                err_msg = plan.parameters.get("error_message", f"No computational intent recognized for prompt: '{task_description}'.")
                self.execution_manager.emit_event("COMPUTATION_FAILED", {"error": err_msg})
                return ComputationResult(
                    computation_type="unsupported",
                    method="Intent Classifier",
                    modules_used=[],
                    inputs={"task": task_description},
                    results={},
                    execution_time_ms=duration_ms,
                    success=False,
                    error_message=err_msg,
                    summary=f"Non-computational or unsupported request: '{task_description}'."
                )

            self.execution_manager.emit_event("SELECTING_MATHEMATICAL_MODEL", {
                "domain": domain,
                "operation": operation,
                "modules": plan.required_modules
            })

            # Check if engine is available
            engine = self.engines.get(domain)
            if not engine:
                # Lazy import / fallback
                engine = self._resolve_engine(domain)
                if engine:
                    self.register_engine(domain, engine)

            if not engine:
                raise NotImplementedError(f"No computational engine registered for domain: '{domain}'.")

            # 2. EXECUTE WITH SAFETY TIMEOUT
            self.execution_manager.emit_event("EXECUTING_COMPUTATION", {
                "domain": domain,
                "operation": operation
            })

            handler = getattr(engine, operation, None)
            if not handler and operation == "solve" and hasattr(engine, "solve"):
                handler = engine.solve
            if not handler:
                raise AttributeError(f"Engine '{domain}' has no operation handler for '{operation}'.")

            raw_result = self.execution_manager.run_computation(
                engine_name=f"{domain}:{operation}",
                func=handler,
                use_cache=(domain == "mathematics"),
                cache_params=plan.parameters,
                **plan.parameters
            )

            # 3. VALIDATE & FORMAT
            self.execution_manager.emit_event("VALIDATING_RESULTS", {"domain": domain})
            is_valid, warnings = self.validator.validate_output(raw_result)

            duration_ms = (time.time() - start_time) * 1000
            self.execution_manager.emit_event("COMPUTATION_COMPLETED", {
                "domain": domain,
                "duration_ms": duration_ms
            })

            if isinstance(raw_result, ComputationResult):
                raw_result.execution_time_ms = round(duration_ms, 2)
                return raw_result

            # Wrap into standard ComputationResult
            return ComputationResult(
                computation_type=domain,
                method=f"{domain.capitalize()} Engine ({operation})",
                modules_used=plan.required_modules,
                inputs=plan.parameters,
                results=raw_result if isinstance(raw_result, dict) else {"output": raw_result},
                warnings=warnings,
                execution_time_ms=duration_ms,
                success=is_valid
            )

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self.execution_manager.emit_event("COMPUTATION_FAILED", {"error": str(e)})
            logger.error(f"[ACI Orchestrator Error]: {e}")
            return ComputationResult(
                computation_type="error",
                method="Error Handler",
                modules_used=["orchestrator"],
                inputs={"task": task_description},
                results={},
                execution_time_ms=duration_ms,
                success=False,
                error_message=str(e),
                summary=f"Computation could not be completed: {e}"
            )

    def _resolve_engine(self, domain: str) -> Optional[Any]:
        """Lazy dynamic engine resolver to prevent circular imports."""
        try:
            if domain == "mathematics":
                from app.computation.mathematics.scientific_math import ScientificMathEngine
                return ScientificMathEngine()
            elif domain == "probability":
                from app.computation.probability.statistics import ProbabilityEngine
                return ProbabilityEngine()
            elif domain == "monte_carlo":
                from app.computation.simulation.monte_carlo import MonteCarloEngine
                return MonteCarloEngine()
            elif domain == "physics_simulation":
                from app.computation.simulation.physics_simulation import PhysicsSimulationEngine
                return PhysicsSimulationEngine()
            elif domain == "optimization":
                from app.computation.optimization.optimizer import OptimizationEngine
                return OptimizationEngine()
            elif domain == "network_analysis":
                from app.computation.network.graph_analysis import NetworkAnalysisEngine
                return NetworkAnalysisEngine()
            elif domain == "forecasting":
                from app.computation.prediction.forecasting import PredictiveForecastingEngine
                return PredictiveForecastingEngine()
        except ImportError as e:
            logger.warning(f"[ACI Orchestrator] Engine for '{domain}' not yet implemented or import failed: {e}")
        return None

aci_orchestrator = ComputationalOrchestrator()
