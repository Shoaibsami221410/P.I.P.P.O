"""
Simulation and Modeling Subsystem for ACI.
"""

from app.computation.simulation.monte_carlo import MonteCarloEngine
from app.computation.simulation.physics_simulation import PhysicsSimulationEngine
from app.computation.orchestrator import aci_orchestrator

_mc = MonteCarloEngine()
_phys = PhysicsSimulationEngine()

aci_orchestrator.register_engine("monte_carlo", _mc)
aci_orchestrator.register_engine("physics_simulation", _phys)

__all__ = ["MonteCarloEngine", "PhysicsSimulationEngine"]
