"""Dijkstra's shortest path algorithm implementation from scratch.

Serves as the baseline planner for AUV navigation and benchmark verification.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import time
from typing import Dict, List, Optional, Set, Tuple

from .graph import NavigationGraph, Node


@dataclass
class DijkstraResult:
    """Search statistics and output from Dijkstra's algorithm."""
    path: List[Node] = field(default_factory=list)
    cost: float = float('inf')
    expanded_nodes: int = 0
    runtime_sec: float = 0.0
    success: bool = False
    distances: Dict[Node, float] = field(default_factory=dict)
    predecessors: Dict[Node, Optional[Node]] = field(default_factory=dict)


class DijkstraPlanner:
    """Baseline shortest-path pathfinder on a directed graph using Dijkstra's algorithm."""

    def __init__(self, graph: NavigationGraph):
        self.graph = graph

    def plan(self, start: Node, goal: Node) -> DijkstraResult:
        """Compute the global minimum-cost path from start to goal.
        
        Args:
            start: Grid coordinates (gx, gy) of the source node.
            goal: Grid coordinates (gx, gy) of the destination node.
            
        Returns:
            DijkstraResult containing the optimal route, total cost, expanded node count, and runtime.
        """
        t0 = time.perf_counter()

        # Handle blocked start or goal
        if self.graph.is_blocked(start) or self.graph.is_blocked(goal):
            return DijkstraResult(
                path=[],
                cost=float('inf'),
                expanded_nodes=0,
                runtime_sec=time.perf_counter() - t0,
                success=False
            )

        # Handle start == goal
        if start == goal:
            return DijkstraResult(
                path=[start],
                cost=0.0,
                expanded_nodes=0,
                runtime_sec=time.perf_counter() - t0,
                success=True,
                distances={start: 0.0},
                predecessors={start: None}
            )

        # Priority queue storing tuples: (cumulative_distance, node)
        pq: List[Tuple[float, Node]] = []
        heapq.heappush(pq, (0.0, start))

        distances: Dict[Node, float] = defaultdict(lambda: float('inf'))
        distances[start] = 0.0

        predecessors: Dict[Node, Optional[Node]] = {start: None}
        visited: Set[Node] = set()
        expanded_count = 0

        while pq:
            curr_dist, u = heapq.heappop(pq)

            if u in visited:
                continue
            visited.add(u)
            expanded_count += 1

            # Early exit once destination is extracted from priority queue
            if u == goal:
                break

            # Explore all directed outgoing transitions
            for v in self.graph.successors(u):
                if v in visited:
                    continue

                edge_cost = self.graph.get_cost(u, v)
                if edge_cost == float('inf'):
                    continue

                tentative_dist = curr_dist + edge_cost
                if tentative_dist < distances[v]:
                    distances[v] = tentative_dist
                    predecessors[v] = u
                    heapq.heappush(pq, (tentative_dist, v))

        t1 = time.perf_counter()

        # Check reachability of goal
        if goal not in visited or distances[goal] == float('inf'):
            return DijkstraResult(
                path=[],
                cost=float('inf'),
                expanded_nodes=expanded_count,
                runtime_sec=t1 - t0,
                success=False,
                distances=dict(distances),
                predecessors=predecessors
            )

        # Reconstruct path backwards from goal to start
        path: List[Node] = []
        curr: Optional[Node] = goal
        while curr is not None:
            path.append(curr)
            curr = predecessors.get(curr)
        path.reverse()

        return DijkstraResult(
            path=path,
            cost=distances[goal],
            expanded_nodes=expanded_count,
            runtime_sec=t1 - t0,
            success=True,
            distances=dict(distances),
            predecessors=predecessors
        )
