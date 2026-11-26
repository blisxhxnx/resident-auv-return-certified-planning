"""Obstacle representations and collision clearance management."""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Set, Tuple


@dataclass
class Obstacle:
    """Represents a subsea obstacle (rock, boulder, debris, fallen pipe)."""
    id: int
    x: float
    y: float
    z: float = 0.5
    radius: float = 1.0       # Physical collision boundary radius (m)
    height: float = 1.2       # Height off seabed (m)
    shape_type: str = "rock"  # "rock", "boulder", "box", "cylinder"
    is_dynamic: bool = False  # True if spawned or removed during mission
    pybullet_id: Optional[int] = None
    color: Tuple[float, float, float, float] = (0.45, 0.40, 0.35, 1.0)


class ObstacleManager:
    """Manages static and dynamic underwater obstacles and safety margins."""

    def __init__(self, safety_clearance: float = 1.0, use_default_obstacles: bool = True):
        self.safety_clearance = safety_clearance
        self.obstacles: List[Obstacle] = []
        self._next_id = 1
        if use_default_obstacles:
            self._setup_default_obstacles()

    def _setup_default_obstacles(self):
        """Create an interesting, realistic distribution of underwater rocks and debris.
        
        Positioned around the pipeline corridor to test routing, clearance, and replanning.
        """
        # Static rocks and boulders
        rock_specs = [
            # (x, y, radius, height, shape_type)
            (6.0, 8.5, 1.2, 1.5, "rock"),
            (11.0, 4.0, 1.0, 1.2, "boulder"),
            (15.0, 13.5, 1.4, 1.8, "rock"),
            (23.0, 8.0, 1.3, 1.4, "boulder"),
            (26.0, 15.0, 1.1, 1.3, "rock"),
            (32.0, 11.5, 1.2, 1.6, "boulder"),
            (35.0, 19.5, 1.0, 1.0, "rock"),
            (8.0, 14.0, 1.3, 1.5, "box"),  # Sunken cargo crate debris
            (17.0, 6.0, 1.1, 1.1, "rock"),
            (28.0, 6.5, 1.2, 1.4, "boulder")
        ]

        for x, y, r, h, stype in rock_specs:
            self.add_obstacle(x, y, radius=r, height=h, shape_type=stype, is_dynamic=False)

    def add_obstacle(self, x: float, y: float, radius: float = 1.2, height: float = 1.5,
                     shape_type: str = "rock", is_dynamic: bool = False,
                     color: Tuple[float, float, float, float] = None) -> Obstacle:
        """Add an obstacle to the environment."""
        if color is None:
            if is_dynamic:
                color = (0.85, 0.25, 0.20, 1.0)  # Bright red for dynamic newly dropped rock
            else:
                color = (0.45, 0.40, 0.35, 1.0)  # Natural rocky slate

        obs = Obstacle(
            id=self._next_id,
            x=x,
            y=y,
            z=height * 0.5,
            radius=radius,
            height=height,
            shape_type=shape_type,
            is_dynamic=is_dynamic,
            color=color
        )
        self._next_id += 1
        self.obstacles.append(obs)
        return obs

    def remove_obstacle(self, obstacle_id: int) -> Optional[Obstacle]:
        """Remove an obstacle by ID (e.g. debris cleared or dynamic rock removed)."""
        for i, obs in enumerate(self.obstacles):
            if obs.id == obstacle_id:
                return self.obstacles.pop(i)
        return None

    def get_dynamic_obstacles(self) -> List[Obstacle]:
        """Return list of dynamically placed obstacles."""
        return [obs for obs in self.obstacles if obs.is_dynamic]

    def is_point_blocked(self, px: float, py: float, extra_clearance: float = 0.0) -> bool:
        """Check if world coordinate (px, py) violates obstacle safety boundaries."""
        effective_clearance = self.safety_clearance + extra_clearance
        for obs in self.obstacles:
            dist = math.hypot(px - obs.x, py - obs.y)
            if dist <= (obs.radius + effective_clearance):
                return True
        return False

    def get_blocked_grid_cells(self, grid_nodes: List[Tuple[float, float]]) -> Set[Tuple[float, float]]:
        """Return set of grid coordinates blocked by obstacles including safety clearance."""
        blocked = set()
        for pt in grid_nodes:
            if self.is_point_blocked(pt[0], pt[1]):
                blocked.add(pt)
        return blocked

    def find_obstacles_near(self, x: float, y: float, search_radius: float) -> List[Obstacle]:
        """Find obstacles within radius of (x, y)."""
        nearby = []
        for obs in self.obstacles:
            if math.hypot(x - obs.x, y - obs.y) <= (search_radius + obs.radius):
                nearby.append(obs)
        return nearby
