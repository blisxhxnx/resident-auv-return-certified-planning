"""Simulation environment and physics models for resident AUV."""

from .dynamics import AUV3DOFDynamics, AUVState
from .thrusters import ThrusterSystem, ThrusterConfig
from .currents import CurrentField, CurrentConfig
from .battery import BatterySystem, BatteryConfig
from .obstacles import DynamicObstacle, StaticStructure, ObstacleWorld
from .sensors import SensorSuite, SensorConfig, ObstacleDetection
from .world import SubseaWorld, SimulationConfig

__all__ = [
    "AUV3DOFDynamics",
    "AUVState",
    "ThrusterSystem",
    "ThrusterConfig",
    "CurrentField",
    "CurrentConfig",
    "BatterySystem",
    "BatteryConfig",
    "DynamicObstacle",
    "StaticStructure",
    "ObstacleWorld",
    "SensorSuite",
    "SensorConfig",
    "ObstacleDetection",
    "SubseaWorld",
    "SimulationConfig",
]
