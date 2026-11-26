"""Path evaluation, validation, and smoothing utilities."""

import math
from typing import Callable, List, Optional, Tuple

from .graph import NavigationGraph, Node


def path_length(path: List[Node], grid_to_world: Callable[[Node], Tuple[float, float]]) -> float:
    """Calculate cumulative Euclidean geometric distance of a path in meters."""
    if not path or len(path) < 2:
        return 0.0
    total_dist = 0.0
    for i in range(len(path) - 1):
        p1 = grid_to_world(path[i])
        p2 = grid_to_world(path[i + 1])
        total_dist += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return total_dist


def path_cost(path: List[Node], graph: NavigationGraph) -> float:
    """Calculate cumulative traversal cost along the graph edges."""
    if not path or len(path) < 2:
        return 0.0
    total_cost = 0.0
    for i in range(len(path) - 1):
        c = graph.get_cost(path[i], path[i + 1])
        if c == float('inf'):
            return float('inf')
        total_cost += c
    return total_cost


def validate_path_collision_free(path: List[Node], graph: NavigationGraph) -> bool:
    """Verify that every node is unblocked and every transition has finite cost without corner cutting."""
    if not path:
        return False
    if len(path) == 1:
        return not graph.is_blocked(path[0])

    for i in range(len(path) - 1):
        u = path[i]
        v = path[i + 1]
        if graph.is_blocked(u) or graph.is_blocked(v):
            return False
        if not graph.can_transition(u, v):
            return False
        if graph.get_cost(u, v) == float('inf'):
            return False
    return True


def smooth_waypoints(path: List[Node],
                     grid_to_world: Callable[[Node], Tuple[float, float]],
                     z_altitude: float = 1.8) -> List[Tuple[float, float, float]]:
    """Convert grid nodes into 3D world waypoints (x, y, z) for AUV tracking."""
    if not path:
        return []
    waypoints = []
    for node in path:
        wx, wy = grid_to_world(node)
        waypoints.append((wx, wy, z_altitude))
    return waypoints
