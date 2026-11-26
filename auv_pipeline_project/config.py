"""Simulation and planning configuration parameters for AUV Pipeline Inspection.

Stage 1: Core AUV Simulation, Dijkstra baseline planner, and LPA* dynamic replanner.
"""

from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class WorldConfig:
    """Subsea 3D world parameters."""
    x_min: float = 0.0
    x_max: float = 40.0
    y_min: float = 0.0
    y_max: float = 24.0
    z_seabed: float = 0.0
    pipeline_depth: float = 0.4
    auv_altitude: float = 1.8
    cell_size: float = 1.0  # Resolution of the 2D navigation grid (meters)
    grid_width: int = 41   # (40 - 0) / 1.0 + 1
    grid_height: int = 25  # (24 - 0) / 1.0 + 1

    # Pipeline route: waypoints defining the subsea pipeline center line
    pipeline_waypoints: List[Tuple[float, float]] = field(default_factory=lambda: [
        (2.0, 6.0),
        (10.0, 7.5),
        (20.0, 11.0),
        (30.0, 14.5),
        (38.0, 16.0)
    ])
    pipeline_radius: float = 0.35  # Outer pipe radius (meters)

    # Mission endpoints
    start_pos: Tuple[float, float] = (2.0, 5.0)
    goal_pos: Tuple[float, float] = (38.0, 17.0)


@dataclass
class PlanningConfig:
    """Graph navigation and search parameters."""
    allow_diagonal: bool = True
    cardinal_cost: float = 1.0
    diagonal_cost: float = 1.4142135623730951  # sqrt(2)
    
    # Strictly disallow cutting diagonally across adjacent obstacle corners
    prevent_corner_cutting: bool = True
    
    # Obstacle clearance around rocks/debris (meters)
    safety_clearance: float = 1.0
    
    # Heuristic for LPA*: "euclidean" (admissible & consistent) or "zero" (Dijkstra-equivalent)
    heuristic_type: str = "euclidean"
    heuristic_weight: float = 1.0


@dataclass
class CurrentConfig:
    """Simplified ocean current vector field parameters."""
    # Base velocity components (m/s)
    base_u: float = 0.45  # Eastward current (+X)
    base_v: float = 0.15  # Northward current (+Y)
    
    # Jet stream corridor parameters (stronger current near pipeline)
    corridor_active: bool = True
    jet_peak_velocity: float = 0.8
    jet_y_center: float = 11.0
    jet_y_width: float = 6.0

    # Cost influence model coefficients:
    # effective_cost = distance * max(min_cost_factor, 1.0 - alpha * v_along + gamma * v_cross)
    alpha_favorable: float = 0.40  # Energy saving when moving with current
    beta_opposing: float = 0.85    # Extra energy expenditure when pushing against current
    gamma_cross: float = 0.35      # Steering / drift correction effort across current
    min_cost_factor: float = 0.25  # Strictly non-negative lower bound


@dataclass
class AUVConfig:
    """AUV kinematic and geometric specifications."""
    nominal_speed: float = 1.8       # Cruising velocity (m/s)
    angular_speed: float = 2.5       # Yaw alignment speed (rad/s)
    waypoint_reach_radius: float = 0.45 # Waypoint tolerance (m)
    body_length: float = 1.7        # Torpedo length (m)
    body_radius: float = 0.22        # Hull radius (m)
    color_hull: Tuple[float, float, float, float] = (0.98, 0.82, 0.08, 1.0) # Vivid Yellow
    color_fins: Tuple[float, float, float, float] = (0.15, 0.15, 0.18, 1.0) # Dark Slate


@dataclass
class SimulationConfig:
    """Main simulation loop and demonstration settings."""
    time_step: float = 1.0 / 60.0
    gui: bool = True
    auto_trigger_replan: bool = True
    replan_trigger_waypoint_idx: int = 8  # Trigger dynamic rock fall mid-mission
    log_interval: int = 30
