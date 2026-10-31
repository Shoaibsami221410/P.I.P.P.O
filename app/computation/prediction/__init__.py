"""
Predictive Intelligence Subsystem for ACI.
"""

from app.computation.prediction.forecasting import PredictiveForecastingEngine
from app.computation.orchestrator import aci_orchestrator

_pred = PredictiveForecastingEngine()
aci_orchestrator.register_engine("forecasting", _pred)

__all__ = ["PredictiveForecastingEngine"]
