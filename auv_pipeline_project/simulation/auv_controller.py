"""Kinematic path-following controller for AUV subsea navigation.

Provides smooth waypoint guidance, heading alignment, safety validation,
and automatic pausing when downstream obstacles invalidate the route.
"""

from enum import Enum
import math
from typing import Callable, List, Optional, Tuple

from ..config import AUVConfig
from ..planning.graph import NavigationGraph, Node
from .auv_model import AUVModel


class AUVState(Enum):
    IDLE = "IDLE"
    NAVIGATING = "NAVIGATING"
    PAUSED = "PAUSED"
    ROUTE_BLOCKED = "ROUTE_BLOCKED"
    ARRIVED = "ARRIVED"


class AUVController:
    """Kinematic trajectory follower and path supervisor."""

    def __init__(self, auv_model: AUVModel, config: AUVConfig = None):
        self.auv = auv_model
        self.config = config or AUVConfig()

        self.waypoints_3d: List[Tuple[float, float, float]] = []
        self.grid_path: List[Node] = []
        self.current_wp_idx: int = 0
        self.state: AUVState = AUVState.IDLE

        self.speed: float = self.config.nominal_speed
        self.reach_radius: float = self.config.waypoint_reach_radius
        self.angular_speed: float = self.config.angular_speed

        self.current_pos: List[float] = list(self.auv.get_position())
        self.current_yaw: float = self.auv.get_yaw()

    def set_route(self, grid_path: List[Node], waypoints_3d: List[Tuple[float, float, float]]):
        """Assign new trajectory to vehicle and start navigation."""
        self.grid_path = list(grid_path)
        self.waypoints_3d = list(waypoints_3d)
        self.current_wp_idx = 0

        if not self.waypoints_3d:
            self.state = AUVState.IDLE
        else:
            self.state = AUVState.NAVIGATING

    def update_route_after_replan(self, new_grid_path: List[Node], new_waypoints_3d: List[Tuple[float, float, float]]):
        """Update active route after LPA* replanning without jumping the vehicle pose."""
        self.grid_path = list(new_grid_path)
        self.waypoints_3d = list(new_waypoints_3d)

        # Find closest upcoming waypoint on new path
        if not self.waypoints_3d:
            self.state = AUVState.ROUTE_BLOCKED
            return

        best_idx = 0
        min_d = float('inf')
        for i, wp in enumerate(self.waypoints_3d):
            d = math.hypot(wp[0] - self.current_pos[0], wp[1] - self.current_pos[1])
            if d < min_d:
                min_d = d
                best_idx = i

        self.current_wp_idx = best_idx
        self.state = AUVState.NAVIGATING

    def check_route_validity(self, graph: NavigationGraph) -> bool:
        """Verify that remaining route does not intersect any newly placed obstacles."""
        if self.state not in (AUVState.NAVIGATING, AUVState.PAUSED):
            return True

        if not self.grid_path:
            return False

        # Check path from current waypoint onward
        start_check = max(0, self.current_wp_idx)
        for i in range(start_check, len(self.grid_path)):
            node = self.grid_path[i]
            if graph.is_blocked(node):
                self.state = AUVState.ROUTE_BLOCKED
                return False

        for i in range(start_check, len(self.grid_path) - 1):
            u = self.grid_path[i]
            v = self.grid_path[i + 1]
            if graph.get_cost(u, v) == float('inf'):
                self.state = AUVState.ROUTE_BLOCKED
                return False

        return True

    def pause(self):
        """Pause vehicle movement."""
        if self.state == AUVState.NAVIGATING:
            self.state = AUVState.PAUSED

    def resume(self):
        """Resume vehicle movement if route is valid."""
        if self.state == AUVState.PAUSED and self.waypoints_3d:
            self.state = AUVState.NAVIGATING

    def step(self, dt: float, graph: Optional[NavigationGraph] = None) -> AUVState:
        """Advance vehicle motion toward next waypoint.
        
        Args:
            dt: Time step (seconds)
            graph: Optional graph to perform continuous collision checking
            
        Returns:
            Current AUVState.
        """
        if self.state != AUVState.NAVIGATING:
            return self.state

        # Periodic route safety check
        if graph is not None and not self.check_route_validity(graph):
            return self.state

        if self.current_wp_idx >= len(self.waypoints_3d):
            self.state = AUVState.ARRIVED
            return self.state

        target_wp = self.waypoints_3d[self.current_wp_idx]
        dx = target_wp[0] - self.current_pos[0]
        dy = target_wp[1] - self.current_pos[1]
        dist_xy = math.hypot(dx, dy)

        # Check if current waypoint reached
        if dist_xy <= self.reach_radius:
            self.current_wp_idx += 1
            if self.current_wp_idx >= len(self.waypoints_3d):
                self.state = AUVState.ARRIVED
                return self.state
            target_wp = self.waypoints_3d[self.current_wp_idx]
            dx = target_wp[0] - self.current_pos[0]
            dy = target_wp[1] - self.current_pos[1]
            dist_xy = math.hypot(dx, dy)

        # Desired heading yaw angle
        target_yaw = math.atan2(dy, dx)
        angle_diff = (target_yaw - self.current_yaw + math.pi) % (2.0 * math.pi) - math.pi

        # Smooth yaw rotation
        max_rot = self.angular_speed * dt
        if abs(angle_diff) <= max_rot:
            self.current_yaw = target_yaw
        else:
            self.current_yaw += math.copysign(max_rot, angle_diff)

        # Translate forward
        step_dist = min(dist_xy, self.speed * dt)
        step_x = step_dist * math.cos(self.current_yaw)
        step_y = step_dist * math.sin(self.current_yaw)

        # Altitude smooth tracking
        dz = target_wp[2] - self.current_pos[2]
        step_z = math.copysign(min(abs(dz), 0.5 * dt), dz) if abs(dz) > 0.02 else 0.0

        self.current_pos[0] += step_x
        self.current_pos[1] += step_y
        self.current_pos[2] += step_z

        # Update PyBullet visual model
        self.auv.set_pose(tuple(self.current_pos), self.current_yaw)
        return self.state
