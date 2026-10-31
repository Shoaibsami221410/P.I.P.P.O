"""
Network and Graph Intelligence Subsystem for ACI.
"""

from app.computation.network.graph_analysis import NetworkAnalysisEngine
from app.computation.orchestrator import aci_orchestrator

_net = NetworkAnalysisEngine()
aci_orchestrator.register_engine("network_analysis", _net)

__all__ = ["NetworkAnalysisEngine"]
