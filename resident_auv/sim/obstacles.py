"""Dynamic obstacles and static subsea infrastructure."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import numpy as np


@dataclass
class DynamicObstacle:
    """A moving subsea entity (e.g. crossing ROV, survey vessel, crane tether load)."""
    id: str
    radius: float = 1.5                # Collision radius (m)
    x: float = 0.0                     # Current position X (m)
    y: float = 0.0                     # Current position Y (m)
    vx: float = 0.0                    # Velocity X (m/s)
    vy: float = 0.0                    # Velocity Y (m/s)
    motion_type: Literal["constant_velocity", "sinusoidal", "loiter"] = "constant_velocity"
    active_from: float = 0.0           # Time when obstacle enters domain (s)
    
    # Parameters for sinusoidal motion
    sin_amplitude: float = 2.0
    sin_period: float = 20.0
    _t_internal: float = 0.0
    _init_x: float = field(init=False)
    _init_y: float = field(init=False)

    def __post_init__(self):
        self._init_x = self.x
        self._init_y = self.y

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=float)

    def step(self, dt: float, current_time: float) -> None:
        """Advance obstacle motion forward in time."""
        if current_time < self.active_from:
            return
            
        self._t_internal += dt
        
        if self.motion_type == "constant_velocity":
            self.x += self.vx * dt
            self.y += self.vy * dt
        elif self.motion_type == "sinusoidal":
            # Progress linearly along velocity vector, oscillate orthogonal
            speed = np.hypot(self.vx, self.vy)
            if speed > 1e-4:
                ux, uy = self.vx / speed, self.vy / speed
                nx, ny = -uy, ux
                phase = 2.0 * np.pi * self._t_internal / self.sin_period
                lin_dist = speed * self._t_internal
                osc_dist = self.sin_amplitude * np.sin(phase)
                self.x = self._init_x + ux * lin_dist + nx * osc_dist
                self.y = self._init_y + uy * lin_dist + ny * osc_dist
            else:
                self.x = self._init_x + self.sin_amplitude * np.sin(2.0 * np.pi * self._t_internal / self.sin_period)
        elif self.motion_type == "loiter":
            # Orbit around initial point
            omega = 2.0 * np.pi / max(self.sin_period, 1.0)
            self.x = self._init_x + self.sin_amplitude * np.cos(omega * self._t_internal)
            self.y = self._init_y + self.sin_amplitude * np.sin(omega * self._t_internal)


@dataclass
class StaticStructure:
    """Stationary subsea infrastructure (pipeline, manifold, wellhead)."""
    id: str
    x: float
    y: float
    radius: float = 1.2
    structure_type: str = "wellhead"    # "wellhead", "pipeline", "dock"


class ObstacleWorld:
    """Manages all dynamic and static obstacles in the subsea environment."""

    def __init__(self):
        self.dynamic_obstacles: list[DynamicObstacle] = []
        self.static_structures: list[StaticStructure] = []

    def add_dynamic_obstacle(self, obs: DynamicObstacle) -> None:
        self.dynamic_obstacles.append(obs)

    def add_static_structure(self, s: StaticStructure) -> None:
        self.static_structures.append(s)

    def remove_dynamic_obstacle(self, obstacle_id: str) -> bool:
        """Remove a dynamic obstacle by id. Returns True if one was removed."""
        n0 = len(self.dynamic_obstacles)
        self.dynamic_obstacles = [o for o in self.dynamic_obstacles if o.id != obstacle_id]
        return len(self.dynamic_obstacles) != n0

    def step(self, dt: float, current_time: float) -> None:
        for obs in self.dynamic_obstacles:
            obs.step(dt, current_time)

    def check_collision(
        self, auv_x: float, auv_y: float, auv_radius: float, current_time: float | None = None
    ) -> tuple[bool, str, float]:
        """Check if AUV collides with any object.

        Returns (is_collided, obstacle_id_or_empty, min_clearance).
        """
        min_clearance = float("inf")
        collided = False
        collision_id = ""

        # Check dynamic obstacles
        for obs in self.dynamic_obstacles:
            if current_time is not None and current_time < obs.active_from:
                continue
            dist = float(np.hypot(auv_x - obs.x, auv_y - obs.y))
            clearance = dist - (auv_radius + obs.radius)
            if clearance < min_clearance:
                min_clearance = clearance
            if clearance <= 0.0:
                collided = True
                collision_id = obs.id

        # Check static structures (excluding dock for collision if docked)
        for st in self.static_structures:
            if st.structure_type == "dock":
                continue
            dist = float(np.hypot(auv_x - st.x, auv_y - st.y))
            clearance = dist - (auv_radius + st.radius)
            if clearance < min_clearance:
                min_clearance = clearance
            if clearance <= 0.0:
                collided = True
                collision_id = st.id

        return collided, collision_id, min_clearance
