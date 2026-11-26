"""Lifelong Planning A* (LPA*) Implementation from Scratch.

Reference:
    Sven Koenig, Maxim Likhachev, and David Furcy.
    "Lifelong Planning A*" - Artificial Intelligence 155 (2004) 93-146.

THEORY & ALGORITHM MECHANICS:
-----------------------------
1. g(v): Current cost-to-come estimate for node v from start.
2. rhs(v): One-step lookahead cost estimate based on g-values of predecessors:
      rhs(s_start) = 0
      rhs(v) = min_{u in Pred(v)} (g(u) + c(u, v))  for v != s_start
3. Vertex Consistency:
      - Locally consistent:   g(v) == rhs(v)
      - Locally overconsistent: g(v) > rhs(v) (cost decreased or newly discovered path)
      - Locally underconsistent: g(v) < rhs(v) (cost increased or edge blocked)
4. Priority Queue (U):
      Contains strictly locally inconsistent vertices (g(v) != rhs(v)).
      Key k(v) = [k1(v), k2(v)]:
         k1(v) = min(g(v), rhs(v)) + h(v, goal)
         k2(v) = min(g(v), rhs(v))
      Ordered lexicographically: k(u) < k(v) iff k1(u) < k1(v) or (k1(u) == k1(v) and k2(u) < k2(v)).
5. UpdateVertex(v):
      Updates rhs(v) according to the lookahead equation.
      Removes v from U if it was present.
      If g(v) != rhs(v), inserts v into U with its newly computed key.
6. ComputeShortestPath():
      Repeatedly processes vertices with minimum key until:
         TopKey() >= CalculateKey(s_goal) AND g(s_goal) == rhs(s_goal).
      - If u is overconsistent (g(u) > rhs(u)):
           g(u) = rhs(u)
           Update all successors s in Succ(u).
      - If u is underconsistent (g(u) < rhs(u)):
           g(u) = inf
           UpdateVertex(u) and all successors s in Succ(u).
7. Incremental Replanning:
      When edges change cost:
         For each changed edge (u, v):
            UpdateVertex(v)
         Then run ComputeShortestPath().
      Previous g and rhs values are REUSED across replanning steps without re-initialization!
"""

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from .graph import NavigationGraph, Node


@dataclass
class LPAStarResult:
    """Outcome and diagnostics of an LPA* planning or replanning iteration."""
    path: List[Node] = field(default_factory=list)
    cost: float = float('inf')
    expanded_nodes: int = 0
    runtime_sec: float = 0.0
    success: bool = False
    g_values: Dict[Node, float] = field(default_factory=dict)
    rhs_values: Dict[Node, float] = field(default_factory=dict)
    queue_size: int = 0
    affected_vertices: int = 0          # Vertices passed to UpdateVertex from changed edges
    expanded_list: List[Node] = field(default_factory=list)  # Vertices expanded in this call


class LPAStarPlanner:
    """Lifelong Planning A* incremental path planner."""

    def __init__(self,
                 graph: NavigationGraph,
                 heuristic_type: str = "euclidean",
                 min_cost_factor: float = 0.25):
        self.graph = graph
        self.heuristic_type = heuristic_type
        self.min_cost_factor = min_cost_factor

        self.start: Optional[Node] = None
        self.goal: Optional[Node] = None

        # LPA* internal state
        self.g: Dict[Node, float] = defaultdict(lambda: float('inf'))
        self.rhs: Dict[Node, float] = defaultdict(lambda: float('inf'))

        # Priority queue management
        # Open set dictionary maps: node -> (k1, k2)
        self.open_set: Dict[Node, Tuple[float, float]] = {}
        # Min-heap stores: (k1, k2, entry_id, node)
        self.heap: List[Tuple[float, float, int, Node]] = []
        self._entry_id: int = 0

        # Diagnostics & counters
        self.expanded_count: int = 0
        self.total_replans: int = 0
        # Vertices expanded during the most recent ComputeShortestPath() call (diagnostics only)
        self.last_expanded: List[Node] = []

    def heuristic(self, u: Node, v: Node) -> float:
        """Admissible and consistent heuristic function."""
        if self.heuristic_type == "zero":
            return 0.0

        # Euclidean distance in world meters
        p1 = self.graph.grid_to_world(u)
        p2 = self.graph.grid_to_world(v)
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

        # Scaled by minimum possible edge cost factor to guarantee admissibility
        # under ocean current variations: h(u, v) <= c(u, v)
        return dist * self.min_cost_factor

    def calculate_key(self, u: Node) -> Tuple[float, float]:
        """Compute key k(u) = [min(g(u), rhs(u)) + h(u, goal), min(g(u), rhs(u))]."""
        m = min(self.g[u], self.rhs[u])
        if m == float('inf'):
            return (float('inf'), float('inf'))
        h = self.heuristic(u, self.goal)
        return (m + h, m)

    def _heap_insert(self, u: Node, key: Tuple[float, float]):
        """Push node u into the priority queue."""
        self.open_set[u] = key
        self._entry_id += 1
        heapq.heappush(self.heap, (key[0], key[1], self._entry_id, u))

    def _heap_remove(self, u: Node):
        """Remove node u from the active open set (lazy deletion in heap)."""
        self.open_set.pop(u, None)

    def top_key(self) -> Tuple[float, float]:
        """Return the lowest key in the priority queue, discarding stale entries."""
        while self.heap:
            k1, k2, _, u = self.heap[0]
            if u in self.open_set and self.open_set[u] == (k1, k2):
                return (k1, k2)
            heapq.heappop(self.heap)
        return (float('inf'), float('inf'))

    def _pop_top(self) -> Optional[Node]:
        """Extract the vertex with the lowest key from the priority queue."""
        while self.heap:
            k1, k2, _, u = heapq.heappop(self.heap)
            if u in self.open_set and self.open_set[u] == (k1, k2):
                del self.open_set[u]
                return u
        return None

    def initialize(self, start: Node, goal: Node):
        """Initialize LPA* data structures for a fresh search.
        
        All g(v) and rhs(v) are set to infinity, except rhs(start) = 0.
        Start is inserted into the priority queue.
        """
        self.start = start
        self.goal = goal
        self.g.clear()
        self.rhs.clear()
        self.open_set.clear()
        self.heap.clear()
        self._entry_id = 0
        self.expanded_count = 0
        self.total_replans = 0

        self.rhs[self.start] = 0.0
        self._heap_insert(self.start, self.calculate_key(self.start))

    def update_vertex(self, u: Node):
        """Update the one-step lookahead cost rhs(u) and priority queue membership of vertex u."""
        if u != self.start:
            # rhs(u) = min_{p in Pred(u)} (g(p) + c(p, u))
            min_rhs = float('inf')
            for p in self.graph.predecessors(u):
                cost = self.graph.get_cost(p, u)
                if cost < float('inf') and self.g[p] < float('inf'):
                    val = self.g[p] + cost
                    if val < min_rhs:
                        min_rhs = val
            self.rhs[u] = min_rhs

        # If u is in U, remove it
        if u in self.open_set:
            self._heap_remove(u)

        # If locally inconsistent (g(u) != rhs(u)), insert with new key
        if not math.isclose(self.g[u], self.rhs[u], abs_tol=1e-9):
            self._heap_insert(u, self.calculate_key(u))

    def compute_shortest_path(self) -> int:
        """Process inconsistent vertices until goal is locally consistent and priority condition holds.
        
        Returns:
            Number of vertex expansions during this call.
        """
        expansions_this_round = 0
        self.last_expanded = []

        while (self.top_key() < self.calculate_key(self.goal) or
               not math.isclose(self.rhs[self.goal], self.g[self.goal], abs_tol=1e-9)):
            u = self._pop_top()
            if u is None:
                # Priority queue is empty; goal may be disconnected
                break

            expansions_this_round += 1
            self.expanded_count += 1
            self.last_expanded.append(u)

            if self.g[u] > self.rhs[u]:
                # Locally overconsistent: g(u) decreases
                self.g[u] = self.rhs[u]
                for s in self.graph.successors(u):
                    self.update_vertex(s)
            else:
                # Locally underconsistent: g(u) was too optimistic, set to infinity
                self.g[u] = float('inf')
                self.update_vertex(u)
                for s in self.graph.successors(u):
                    self.update_vertex(s)

        return expansions_this_round

    def reconstruct_path(self) -> List[Node]:
        """Extract the optimal path from start to goal following optimal predecessors."""
        if self.start is None or self.goal is None:
            return []
        if self.graph.is_blocked(self.start) or self.graph.is_blocked(self.goal):
            return []
        if self.g[self.goal] == float('inf'):
            return []
        if self.start == self.goal:
            return [self.start]

        path = [self.goal]
        curr = self.goal
        visited_nodes = {self.goal}

        # Backtrack from goal to start
        while curr != self.start:
            best_pred: Optional[Node] = None
            min_val = float('inf')

            for p in self.graph.predecessors(curr):
                cost = self.graph.get_cost(p, curr)
                if cost < float('inf') and self.g[p] < float('inf'):
                    val = self.g[p] + cost
                    if val < min_val:
                        min_val = val
                        best_pred = p

            if best_pred is None or best_pred in visited_nodes:
                # Disconnected or cycle detected
                return []

            curr = best_pred
            path.append(curr)
            visited_nodes.add(curr)

        path.reverse()
        return path

    def plan_initial(self, start: Node, goal: Node) -> LPAStarResult:
        """Perform initial complete search from start to goal.
        
        Initializes LPA* state, runs ComputeShortestPath(), and extracts optimal path.
        """
        t0 = time.perf_counter()

        if self.graph.is_blocked(start) or self.graph.is_blocked(goal):
            self.start = start
            self.goal = goal
            return LPAStarResult(
                path=[],
                cost=float('inf'),
                expanded_nodes=0,
                runtime_sec=time.perf_counter() - t0,
                success=False,
                queue_size=0
            )

        if start == goal:
            self.start = start
            self.goal = goal
            return LPAStarResult(
                path=[start],
                cost=0.0,
                expanded_nodes=0,
                runtime_sec=time.perf_counter() - t0,
                success=True,
                g_values={start: 0.0},
                rhs_values={start: 0.0},
                queue_size=0
            )

        self.initialize(start, goal)
        expansions = self.compute_shortest_path()
        path = self.reconstruct_path()
        cost = self.g[self.goal] if path else float('inf')

        t1 = time.perf_counter()
        return LPAStarResult(
            path=path,
            cost=cost,
            expanded_nodes=expansions,
            runtime_sec=t1 - t0,
            success=(len(path) > 0),
            g_values=dict(self.g),
            rhs_values=dict(self.rhs),
            queue_size=len(self.open_set),
            expanded_list=list(self.last_expanded),
        )

    def replan_incremental(self, changed_edges: List[Tuple[Node, Node, float, float]]) -> LPAStarResult:
        """Incrementally update the shortest path following environment or cost modifications.
        
        CRUCIAL: Reuses the existing g and rhs values. Only vertices affected by the changed edges
        are updated via UpdateVertex, followed by ComputeShortestPath().
        """
        t0 = time.perf_counter()
        self.total_replans += 1

        if not changed_edges:
            # No graph changes occurred
            path = self.reconstruct_path()
            return LPAStarResult(
                path=path,
                cost=self.g[self.goal] if path else float('inf'),
                expanded_nodes=0,
                runtime_sec=time.perf_counter() - t0,
                success=(len(path) > 0),
                queue_size=len(self.open_set)
            )

        # Update all target vertices v of changed directed edges (u, v)
        affected_vertices: Set[Node] = set()
        for u, v, old_cost, new_cost in changed_edges:
            affected_vertices.add(v)

        for v in affected_vertices:
            self.update_vertex(v)

        expansions = self.compute_shortest_path()
        path = self.reconstruct_path()
        cost = self.g[self.goal] if path else float('inf')

        t1 = time.perf_counter()
        return LPAStarResult(
            path=path,
            cost=cost,
            expanded_nodes=expansions,
            runtime_sec=t1 - t0,
            success=(len(path) > 0),
            g_values=dict(self.g),
            rhs_values=dict(self.rhs),
            queue_size=len(self.open_set),
            affected_vertices=len(affected_vertices),
            expanded_list=list(self.last_expanded),
        )

    def set_goal(self, new_goal: Node) -> LPAStarResult:
        """Move the search goal while keeping the root (start) and all g/rhs values.

        g(v) and rhs(v) depend only on the root, so they remain valid. Only the
        priority keys depend on the goal through the heuristic, therefore every
        queued vertex is re-keyed before ComputeShortestPath() is resumed. This is
        the explicit (re-keying) equivalent of the key-modifier used in D* Lite.
        """
        t0 = time.perf_counter()
        if new_goal != self.goal:
            self.goal = new_goal
            self.heap = []
            for u in list(self.open_set.keys()):
                key = self.calculate_key(u)
                self.open_set[u] = key
                self._entry_id += 1
                heapq.heappush(self.heap, (key[0], key[1], self._entry_id, u))
        expansions = self.compute_shortest_path()
        path = self.reconstruct_path()
        cost = self.g[self.goal] if path else float('inf')
        return LPAStarResult(
            path=path,
            cost=cost,
            expanded_nodes=expansions,
            runtime_sec=time.perf_counter() - t0,
            success=(len(path) > 0),
            queue_size=len(self.open_set),
            expanded_list=list(self.last_expanded),
        )
