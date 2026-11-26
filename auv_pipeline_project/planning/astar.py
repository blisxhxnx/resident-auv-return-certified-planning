"""A* graph search on the NavigationGraph (from scratch).

Used for the *initial* path of every mission leg. Incremental changes during a
leg are handled by LPA* (see lpa_star.py), which reuses its previous search.

Heuristic: h(v) = ||p(v) - p(goal)|| * min_cost_factor, where min_cost_factor is a
lower bound on the cost per metre of any edge. h is therefore admissible and
consistent, so the first time the goal is popped its g-value is optimal.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .graph import NavigationGraph, Node


@dataclass
class AStarResult:
    """Outcome and diagnostics of one A* search."""
    path: List[Node] = field(default_factory=list)
    cost: float = float("inf")
    expanded_nodes: int = 0
    runtime_sec: float = 0.0
    success: bool = False
    expanded_list: List[Node] = field(default_factory=list)   # Closed set, in expansion order


class AStarPlanner:
    """Classic A* with a binary heap and lazy deletion."""

    def __init__(self, graph: NavigationGraph, min_cost_factor: float = 1.0):
        self.graph = graph
        self.min_cost_factor = min_cost_factor

    def heuristic(self, u: Node, goal: Node) -> float:
        p1 = self.graph.grid_to_world(u)
        p2 = self.graph.grid_to_world(goal)
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * self.min_cost_factor

    def plan(self, start: Node, goal: Node) -> AStarResult:
        t0 = time.perf_counter()
        if self.graph.is_blocked(start) or self.graph.is_blocked(goal):
            return AStarResult(runtime_sec=time.perf_counter() - t0)
        if start == goal:
            return AStarResult(path=[start], cost=0.0, success=True,
                               runtime_sec=time.perf_counter() - t0)

        g: Dict[Node, float] = {start: 0.0}
        parent: Dict[Node, Optional[Node]] = {start: None}
        closed: set = set()
        expanded: List[Node] = []
        counter = 0
        heap = [(self.heuristic(start, goal), 0.0, counter, start)]

        while heap:
            _, g_u, _, u = heapq.heappop(heap)
            if u in closed or g_u > g.get(u, float("inf")):
                continue
            closed.add(u)
            expanded.append(u)
            if u == goal:
                break
            for v in self.graph.successors(u):
                if v in closed:
                    continue
                c = self.graph.get_cost(u, v)
                if c == float("inf"):
                    continue
                tentative = g_u + c
                if tentative < g.get(v, float("inf")):
                    g[v] = tentative
                    parent[v] = u
                    counter += 1
                    heapq.heappush(heap, (tentative + self.heuristic(v, goal), tentative, counter, v))

        runtime = time.perf_counter() - t0
        if goal not in closed:
            return AStarResult(expanded_nodes=len(expanded), runtime_sec=runtime,
                               expanded_list=expanded)

        path: List[Node] = []
        cur: Optional[Node] = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return AStarResult(path=path, cost=g[goal], expanded_nodes=len(expanded),
                           runtime_sec=runtime, success=True, expanded_list=expanded)
