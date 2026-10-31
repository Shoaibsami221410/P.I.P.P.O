"""
Optimization Intelligence Subsystem for ACI.
"""

from app.computation.optimization.optimizer import OptimizationEngine
from app.computation.orchestrator import aci_orchestrator

_opt = OptimizationEngine()
aci_orchestrator.register_engine("optimization", _opt)

__all__ = ["OptimizationEngine"]
