"""Graph representation for underwater navigation with current-dependent edge costs.

Supports 8-connectivity, strict corner-cutting prevention, safety clearance,
and incremental edge cost updates for dynamic replanning.
"""

import math
from typing import Callable, Dict, List, Optional, Set, Tuple

from ..config import PlanningConfig, WorldConfig
from ..environment.ocean_currents import OceanCurrentField
from ..environment.obstacles import ObstacleManager

Node = Tuple[int, int]  # (grid_x, grid_y)


class NavigationGraph:
    """2D discrete grid graph embedded in 3D subsea space."""

    def __init__(self,
                 world_config: WorldConfig = None,
                 planning_config: PlanningConfig = None,
                 current_field: OceanCurrentField = None,
                 obstacle_manager: ObstacleManager = None,
                 edge_cost_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], float]] = None):
        self.world_cfg = world_config or WorldConfig()
        self.plan_cfg = planning_config or PlanningConfig()
        self.current_field = current_field or OceanCurrentField()
        self.obstacle_mgr = obstacle_manager or ObstacleManager()
        # Optional pluggable traversal-cost model c(p1, p2) for unblocked edges.
        # When None (default) the ocean-current proxy cost model is used unchanged.
        self.edge_cost_fn = edge_cost_fn

        self.cell_size = self.world_cfg.cell_size
        self.width = self.world_cfg.grid_width
        self.height = self.world_cfg.grid_height

        self.x_min = self.world_cfg.x_min
        self.y_min = self.world_cfg.y_min

        # Set of blocked grid cells (including obstacle safety margin)
        self.blocked_nodes: Set[Node] = set()

        # Individually closed directed edges (u, v), e.g. an operator-reported hazard on one
        # segment. Empty by default, so graph behaviour is unchanged unless edges are closed.
        self.closed_edges: Set[Tuple[Node, Node]] = set()

        # Directed edge cost dictionary: (u, v) -> cost
        # Note: edge costs are asymmetric due to ocean currents (c(u, v) != c(v, u))
        self.edge_costs: Dict[Tuple[Node, Node], float] = {}

        # Adjacency maps for efficient lookup
        self._adj_out: Dict[Node, List[Node]] = {}
        self._adj_in: Dict[Node, List[Node]] = {}

        # 8-connected movement deltas
        self.directions: List[Tuple[int, int]] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),   # Cardinal
            (1, 1), (1, -1), (-1, 1), (-1, -1)   # Diagonal
        ]

        self._build_initial_graph()

    def grid_to_world(self, node: Node) -> Tuple[float, float]:
        """Convert grid index (gx, gy) to world coordinate (x, y)."""
        wx = self.x_min + node[0] * self.cell_size
        wy = self.y_min + node[1] * self.cell_size
        return (wx, wy)

    def world_to_grid(self, wx: float, wy: float) -> Node:
        """Convert continuous world coordinate to nearest grid node (gx, gy)."""
        gx = int(round((wx - self.x_min) / self.cell_size))
        gy = int(round((wy - self.y_min) / self.cell_size))
        # Clamp to bounds
        gx = max(0, min(self.width - 1, gx))
        gy = max(0, min(self.height - 1, gy))
        return (gx, gy)

    def is_in_bounds(self, node: Node) -> bool:
        """Check if node is within grid bounds."""
        return 0 <= node[0] < self.width and 0 <= node[1] < self.height

    def is_blocked(self, node: Node) -> bool:
        """Check if node is occupied or blocked by obstacle safety clearance."""
        if not self.is_in_bounds(node):
            return True
        return node in self.blocked_nodes

    def can_transition(self, u: Node, v: Node) -> bool:
        """Check if transition from u to v is topologically valid.
        
        Strictly prevents cutting diagonally through obstacle corners:
        For diagonal move (x, y) -> (x+dx, y+dy), BOTH orthogonal neighbors
        (x+dx, y) and (x, y+dy) must be unblocked.
        """
        if self.is_blocked(u) or self.is_blocked(v):
            return False
        if (u, v) in self.closed_edges:
            return False

        dx = v[0] - u[0]
        dy = v[1] - u[1]

        # Check diagonal corner cutting
        if self.plan_cfg.prevent_corner_cutting and abs(dx) == 1 and abs(dy) == 1:
            corner_1 = (u[0] + dx, u[1])
            corner_2 = (u[0], u[1] + dy)
            if self.is_blocked(corner_1) or self.is_blocked(corner_2):
                return False

        return True

    def calculate_cost(self, u: Node, v: Node) -> float:
        """Calculate directed edge traversal cost from u to v under ocean currents.
        
        Returns float('inf') if transition is blocked or invalid.
        """
        if not self.can_transition(u, v):
            return float('inf')

        p1 = self.grid_to_world(u)
        p2 = self.grid_to_world(v)
        if self.edge_cost_fn is not None:
            return float(self.edge_cost_fn(p1, p2))
        return self.current_field.compute_edge_cost(p1, p2)

    def get_cost(self, u: Node, v: Node) -> float:
        """Get precomputed cost of edge (u, v). Returns float('inf') if blocked/missing."""
        return self.edge_costs.get((u, v), float('inf'))

    def successors(self, u: Node) -> List[Node]:
        """Return all neighbor nodes v where edge cost c(u, v) is finite."""
        if self.is_blocked(u):
            return []
        res = []
        for v in self._adj_out.get(u, []):
            if self.get_cost(u, v) < float('inf'):
                res.append(v)
        return res

    def predecessors(self, v: Node) -> List[Node]:
        """Return all neighbor nodes u where edge cost c(u, v) is finite."""
        if self.is_blocked(v):
            return []
        res = []
        for u in self._adj_in.get(v, []):
            if self.get_cost(u, v) < float('inf'):
                res.append(u)
        return res

    def all_potential_neighbors(self, u: Node) -> List[Node]:
        """Return all geometrically adjacent nodes within grid bounds regardless of blocking."""
        nbrs = []
        for dx, dy in self.directions:
            nbr = (u[0] + dx, u[1] + dy)
            if self.is_in_bounds(nbr):
                nbrs.append(nbr)
        return nbrs

    def _build_initial_graph(self):
        """Construct initial grid nodes, compute obstacle blockages, and populate edge costs."""
        self.blocked_nodes.clear()
        self.edge_costs.clear()
        self._adj_out.clear()
        self._adj_in.clear()

        # 1. Identify initially blocked nodes
        for gx in range(self.width):
            for gy in range(self.height):
                node = (gx, gy)
                wx, wy = self.grid_to_world(node)
                if self.obstacle_mgr.is_point_blocked(wx, wy):
                    self.blocked_nodes.add(node)

        # 2. Populate adjacencies and edge costs
        for gx in range(self.width):
            for gy in range(self.height):
                u = (gx, gy)
                self._adj_out[u] = []
                self._adj_in[u] = []

        for gx in range(self.width):
            for gy in range(self.height):
                u = (gx, gy)
                for dx, dy in self.directions:
                    v = (gx + dx, gy + dy)
                    if self.is_in_bounds(v):
                        self._adj_out[u].append(v)
                        self._adj_in[v].append(u)
                        cost = self.calculate_cost(u, v)
                        self.edge_costs[(u, v)] = cost

    def update_obstacles(self) -> List[Tuple[Node, Node, float, float]]:
        """Recalculate obstacle intersections and update affected edge costs.
        
        Returns:
            changed_edges: List of tuples (u, v, old_cost, new_cost) for every directed edge
            whose cost changed. Used by LPA* for incremental replanning.
        """
        old_blocked = set(self.blocked_nodes)
        new_blocked = set()

        # Check all grid nodes
        for gx in range(self.width):
            for gy in range(self.height):
                node = (gx, gy)
                wx, wy = self.grid_to_world(node)
                if self.obstacle_mgr.is_point_blocked(wx, wy):
                    new_blocked.add(node)

        self.blocked_nodes = new_blocked

        # Find nodes whose blocked status changed
        changed_nodes = old_blocked.symmetric_difference(new_blocked)
        if not changed_nodes:
            return []

        # Find all edges incident to changed nodes or affected by corner cutting
        affected_edges_set = set()
        for node in changed_nodes:
            # All incoming and outgoing edges to this node
            for nbr in self.all_potential_neighbors(node):
                affected_edges_set.add((node, nbr))
                affected_edges_set.add((nbr, node))
            # Also diagonal edges in the 2x2 neighborhood that could be affected by corner cutting
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                d_nbr = (node[0] + dx, node[1] + dy)
                if self.is_in_bounds(d_nbr):
                    c1 = (node[0] + dx, node[1])
                    c2 = (node[0], node[1] + dy)
                    if self.is_in_bounds(c1) and self.is_in_bounds(c2):
                        affected_edges_set.add((c1, c2))
                        affected_edges_set.add((c2, c1))

        changed_edges: List[Tuple[Node, Node, float, float]] = []
        for u, v in affected_edges_set:
            old_cost = self.edge_costs.get((u, v), float('inf'))
            new_cost = self.calculate_cost(u, v)
            if not math.isclose(old_cost, new_cost, abs_tol=1e-9):
                self.edge_costs[(u, v)] = new_cost
                changed_edges.append((u, v, old_cost, new_cost))

        return changed_edges

    def update_ocean_currents(self) -> List[Tuple[Node, Node, float, float]]:
        """Recalculate traversal costs for all unblocked edges after ocean current shift.

        Returns:
            changed_edges: List of tuples (u, v, old_cost, new_cost).
        """
        changed_edges: List[Tuple[Node, Node, float, float]] = []
        for (u, v), old_cost in list(self.edge_costs.items()):
            new_cost = self.calculate_cost(u, v)
            if not math.isclose(old_cost, new_cost, abs_tol=1e-9):
                self.edge_costs[(u, v)] = new_cost
                changed_edges.append((u, v, old_cost, new_cost))
        return changed_edges

    def set_edge_closed(self, u: Node, v: Node, closed: bool) -> List[Tuple[Node, Node, float, float]]:
        """Close (or re-open) the single directed edge u -> v.

        Returns the changed edge list [(u, v, old_cost, new_cost)] for incremental (LPA*) replanning.
        Re-opening recomputes the cost from the current cost model, i.e. restores the original value.
        """
        if (u, v) not in self.edge_costs:
            raise KeyError(f"({u}, {v}) is not an edge of the navigation graph")
        if closed:
            self.closed_edges.add((u, v))
        else:
            self.closed_edges.discard((u, v))
        old_cost = self.edge_costs[(u, v)]
        new_cost = self.calculate_cost(u, v)
        if math.isclose(old_cost, new_cost, abs_tol=1e-9):
            return []
        self.edge_costs[(u, v)] = new_cost
        return [(u, v, old_cost, new_cost)]

    def update_edge_costs(self) -> List[Tuple[Node, Node, float, float]]:
        """Recompute every edge cost after the cost model changed (currents, health, ...)."""
        return self.update_ocean_currents()

    def node_index(self, node: Node) -> int:
        """Flat row-major index of a node (gy * width + gx), used for visualization."""
        return node[1] * self.width + node[0]


class ReversedGraphView:
    """Read-only view of a NavigationGraph with every directed edge reversed.

    Running LPA* on this view roots the search at a fixed target vertex, so that
    g(v) is the optimal cost-to-go from v to the target in the original graph.
    This allows the vehicle (the search 'goal') to move while the LPA* root stays
    fixed, which is required for LPA* incremental replanning on a moving robot.
    """

    def __init__(self, graph: NavigationGraph):
        self.base = graph

    def grid_to_world(self, node: Node) -> Tuple[float, float]:
        return self.base.grid_to_world(node)

    def is_blocked(self, node: Node) -> bool:
        return self.base.is_blocked(node)

    def get_cost(self, u: Node, v: Node) -> float:
        # Reversed edge u -> v corresponds to forward edge v -> u
        return self.base.get_cost(v, u)

    def successors(self, u: Node) -> List[Node]:
        return self.base.predecessors(u)

    def predecessors(self, v: Node) -> List[Node]:
        return self.base.successors(v)

    @staticmethod
    def reverse_changed_edges(
        changed_edges: List[Tuple[Node, Node, float, float]]
    ) -> List[Tuple[Node, Node, float, float]]:
        """Map forward changed edges (u, v) to their reversed counterparts (v, u)."""
        return [(v, u, old, new) for (u, v, old, new) in changed_edges]
