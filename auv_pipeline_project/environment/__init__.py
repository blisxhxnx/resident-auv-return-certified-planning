"""Environment package: bathymetry, obstacles, pipeline, and ocean currents."""
from .obstacles import Obstacle, ObstacleManager
from .ocean_currents import OceanCurrentField
try:  # PyBullet is only needed for the legacy desktop 3D world, not for graph planning
    from .underwater_world import UnderwaterWorld
except ImportError:  # pragma: no cover - optional dependency
    UnderwaterWorld = None

__all__ = ["Obstacle", "ObstacleManager", "OceanCurrentField", "UnderwaterWorld"]
