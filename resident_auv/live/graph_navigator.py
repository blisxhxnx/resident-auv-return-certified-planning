"""Graph-based global navigation layer for the live simulation.

Couples the lattice graph / A* / LPA* implementation of ``auv_pipeline_project``
with the health-belief-conditioned models of ``resident_auv``:

* Vertices: a regular planar lattice at the vehicle's operating depth (the
  vehicle model is 3-DOF planar, so the navigation graph is planar as well).
* Edges: 8-connected with corner-cutting prevention (NavigationGraph).
* Edge cost: predicted energy (J) to traverse the edge, from
  ``HealthConditionedEnergyModel.estimate_path_energy`` evaluated with the
  conservative 5th-percentile health belief, the *estimated* current and the
  belief-conditioned cruise speed.  Health or current changes -> cost changes.
* Blocked vertices: obstacle radius + health-conditioned clearance (the
  adaptive d_safe without the obstacle-radius term).  Health degradation or
  higher belief uncertainty -> larger inflation -> more vertices blocked.
* Initial path of each leg: A* (forward).
* Every later change during a leg: LPA* incremental replanning on the reversed
  graph rooted at the leg target, so g(v) is the cost-to-go and the vehicle can
  move without invalidating the search tree.

Only estimator outputs and operator-reported obstacles are used here; no
simulator ground truth enters this module.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from auv_pipeline_project.config import PlanningConfig, WorldConfig
from auv_pipeline_project.environment.obstacles import ObstacleManager
from auv_pipeline_project.planning.astar import AStarPlanner
from auv_pipeline_project.planning.graph import NavigationGraph, Node, ReversedGraphView
from auv_pipeline_project.planning.lpa_star import LPAStarPlanner
from resident_auv.capability.energy_model import HealthConditionedEnergyModel

INF = float("inf")
# Upper bounds used to build an admissible heuristic (cost per metre lower bound)
V_CRUISE_UPPER = 1.8          # CapabilityEnvelope clips v_cruise_max to <= 1.8 m/s
CURRENT_UPPER = 1.0           # Estimated current is clamped to this magnitude for costing


@dataclass
class PlanRecord:
    """Diagnostics of one planning event, reported verbatim to the UI."""
    algorithm: str                      # "A*" or "LPA*"
    reason: str
    t: float
    expanded: int
    cost_j: float
    runtime_ms: float
    success: bool
    affected_vertices: int = 0
    changed_edges: int = 0
    reference_astar_expanded: Optional[int] = None
    reference_astar_cost_j: Optional[float] = None
    cost_matches_reference: Optional[bool] = None
    route_invalidated: bool = False
    route_changed: bool = False
    explored: List[Node] = field(default_factory=list)


class GraphNavigator:
    """Lattice graph + A* (initial) + LPA* (incremental) route manager."""

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],
        cell_size: float,
        energy_model: HealthConditionedEnergyModel,
        initial_clearance: float,
    ):
        x_min, x_max, y_min, y_max = bounds
        self.cell = float(cell_size)
        width = int(round((x_max - x_min) / self.cell)) + 1
        height = int(round((y_max - y_min) / self.cell)) + 1
        self.world_cfg = WorldConfig(
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
            cell_size=self.cell, grid_width=width, grid_height=height,
        )
        self.energy_model = energy_model
        self.obstacle_mgr = ObstacleManager(safety_clearance=initial_clearance, use_default_obstacles=False)

        # Direction -> edge energy (J). Uniform current estimate => cost depends on direction only.
        self._edge_energy: Dict[Tuple[int, int], float] = {}
        self.cost_theta = np.ones(4)
        self.cost_current = np.zeros(2)
        self.cost_v_cruise = 1.0
        self._compute_edge_energy_table(self.cost_theta, self.cost_current, self.cost_v_cruise)

        self.graph = NavigationGraph(
            world_config=self.world_cfg,
            planning_config=PlanningConfig(),
            obstacle_manager=self.obstacle_mgr,
            edge_cost_fn=self._edge_cost,
        )
        self.reverse_view = ReversedGraphView(self.graph)
        # Admissible & consistent: every edge costs >= P_hotel * dist / (v_cruise_max + |current|)
        self.h_factor = self.energy_model.battery_config.p_hotel / (V_CRUISE_UPPER + CURRENT_UPPER)
        self.astar = AStarPlanner(self.graph, min_cost_factor=self.h_factor)

        # Leg state
        self.lpa: Optional[LPAStarPlanner] = None
        self.leg_key: Optional[str] = None
        self.leg_label: str = ""
        self.leg_target: Optional[Tuple[float, float]] = None
        self.root: Optional[Node] = None
        self.auv_node: Optional[Node] = None
        self.route: List[Node] = []           # Forward route: auv_node ... root
        self.route_kind: str = "none"         # "astar" | "lpa"
        self.route_cost_j: float = INF
        self.leg_unreachable: bool = False
        self.invalidated_route_pts: List[Tuple[float, float]] = []
        self.plan_polyline: List[Tuple[float, float]] = []   # full route as planned (for tracking error)
        self.invalidated_at: Optional[float] = None
        self.last_plan: Optional[PlanRecord] = None
        self.last_record: Optional[PlanRecord] = None
        self.n_astar = 0
        self.n_lpa = 0
        self.operator_obstacles: Dict[str, int] = {}   # external id -> ObstacleManager id
        self._graph_rev = 0                   # bumped on every graph modification (UI cache key)
        self._blocked_cache = None
        self.manual_closures: List[Tuple[Node, Node]] = []   # operator-closed edges (undirected, as placed)
        self.forced_vertex: Optional[Node] = None            # safe back-off vertex after closing the current edge
        self.visited: List[Node] = []                         # vertices the vehicle has passed, in order

    # ------------------------------------------------------------------ geometry
    @property
    def width(self) -> int:
        return self.graph.width

    @property
    def height(self) -> int:
        return self.graph.height

    def node_xy(self, n: Node) -> Tuple[float, float]:
        return self.graph.grid_to_world(n)

    def nearest_free_node(self, x: float, y: float, max_ring: int = 6) -> Optional[Node]:
        base = self.graph.world_to_grid(x, y)
        if not self.graph.is_blocked(base):
            return base
        best, best_d = None, INF
        for ring in range(1, max_ring + 1):
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    if max(abs(dx), abs(dy)) != ring:
                        continue
                    n = (base[0] + dx, base[1] + dy)
                    if self.graph.is_in_bounds(n) and not self.graph.is_blocked(n):
                        wx, wy = self.node_xy(n)
                        d = math.hypot(wx - x, wy - y)
                        if d < best_d:
                            best, best_d = n, d
            if best is not None:
                return best
        return None

    def vehicle_vertex(self, auv_xy: Tuple[float, float]) -> Optional[Node]:
        """Graph vertex the vehicle plans from: the nearest free vertex, unless a safe back-off
        vertex is pending (vehicle was on an edge that was just closed)."""
        if self.forced_vertex is not None:
            fx, fy = self.node_xy(self.forced_vertex)
            if self.graph.is_blocked(self.forced_vertex) or math.hypot(auv_xy[0] - fx, auv_xy[1] - fy) < 0.9:
                self.forced_vertex = None
            else:
                return self.forced_vertex
        return self.nearest_free_node(*auv_xy)

    @staticmethod
    def is_lattice_edge(u: Node, v: Node) -> bool:
        return u != v and abs(u[0] - v[0]) <= 1 and abs(u[1] - v[1]) <= 1

    def route_uses_edge(self, u: Node, v: Node) -> bool:
        return any({a, b} == {u, v} for a, b in zip(self.route[:-1], self.route[1:]))

    def close_edge(self, u: Node, v: Node, auv_xy: Tuple[float, float],
                   motion_dir: Optional[Tuple[float, float]] = None) -> Tuple[list, Optional[Node]]:
        """Close the physical segment u-v (both directed edges). Returns (changed_edges, back_off_vertex)."""
        if not (self.graph.is_in_bounds(u) and self.graph.is_in_bounds(v) and self.is_lattice_edge(u, v)):
            raise ValueError("not an edge of the navigation graph")
        changed = self.graph.set_edge_closed(u, v, True) + self.graph.set_edge_closed(v, u, True)
        self.manual_closures.append((u, v))
        self._graph_rev += 1
        # Safe interruption: vehicle currently on this segment -> plan from the endpoint behind it
        back = None
        (ux, uy), (vx, vy) = self.node_xy(u), self.node_xy(v)
        dx, dy = vx - ux, vy - uy
        L2 = dx * dx + dy * dy
        s_par = ((auv_xy[0] - ux) * dx + (auv_xy[1] - uy) * dy) / L2
        dist = abs((auv_xy[0] - ux) * dy - (auv_xy[1] - uy) * dx) / math.sqrt(L2)
        if dist < 0.6 and 0.12 < s_par < 0.88:
            if motion_dir is not None and math.hypot(*motion_dir) > 1e-6:
                ahead_v = (vx - auv_xy[0]) * motion_dir[0] + (vy - auv_xy[1]) * motion_dir[1]
                back = u if ahead_v > 0 else v
            else:
                back = u if s_par < 0.5 else v
            self.forced_vertex = back
        return changed, back

    def open_edge(self, u: Node, v: Node) -> list:
        """Re-open an operator-closed segment (both directions); original costs are recomputed."""
        changed = self.graph.set_edge_closed(u, v, False) + self.graph.set_edge_closed(v, u, False)
        self.manual_closures = [e for e in self.manual_closures if {e[0], e[1]} != {u, v}]
        self._graph_rev += 1
        return changed

    def in_domain(self, x: float, y: float) -> bool:
        c = self.world_cfg
        return c.x_min <= x <= c.x_max and c.y_min <= y <= c.y_max

    # ------------------------------------------------------------------ cost model
    def _compute_edge_energy_table(self, theta, current, v_cruise) -> None:
        cur = np.asarray(current, dtype=float)
        n = float(np.linalg.norm(cur))
        if n > CURRENT_UPPER:
            cur = cur * (CURRENT_UPPER / n)
        table = {}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                e_j, _ = self.energy_model.estimate_path_energy(
                    path_points=[(0.0, 0.0), (dx * self.cell, dy * self.cell)],
                    cruise_speed=float(v_cruise),
                    deterministic_theta=np.asarray(theta, dtype=float),
                    estimated_current=cur,
                )
                table[(dx, dy)] = float(e_j)
        self._edge_energy = table

    def _edge_cost(self, p1, p2) -> float:
        dx = int(round((p2[0] - p1[0]) / self.cell))
        dy = int(round((p2[1] - p1[1]) / self.cell))
        return self._edge_energy[(dx, dy)]

    def set_cost_model(self, theta, current, v_cruise) -> list:
        """Rebuild edge costs from (health percentile, estimated current, cruise speed)."""
        self.cost_theta = np.asarray(theta, dtype=float).copy()
        self.cost_current = np.asarray(current, dtype=float).copy()
        self.cost_v_cruise = float(v_cruise)
        self._compute_edge_energy_table(self.cost_theta, self.cost_current, self.cost_v_cruise)
        self._graph_rev += 1
        return self.graph.update_edge_costs()

    def set_clearance(self, clearance: float) -> list:
        self.obstacle_mgr.safety_clearance = float(clearance)
        self._graph_rev += 1
        return self.graph.update_obstacles()

    # ------------------------------------------------------------------ obstacles
    def add_map_obstacle(self, x, y, radius, kind="structure") -> int:
        obs = self.obstacle_mgr.add_obstacle(x, y, radius=radius, shape_type=kind, is_dynamic=False)
        return obs.id

    def add_operator_obstacle(self, ext_id: str, x: float, y: float, radius: float) -> list:
        obs = self.obstacle_mgr.add_obstacle(x, y, radius=radius, shape_type="operator_reported", is_dynamic=True)
        self.operator_obstacles[ext_id] = obs.id
        self._graph_rev += 1
        return self.graph.update_obstacles()

    def remove_operator_obstacles(self, ext_ids: List[str]) -> list:
        for ext in ext_ids:
            oid = self.operator_obstacles.pop(ext, None)
            if oid is not None:
                self.obstacle_mgr.remove_obstacle(oid)
        self._graph_rev += 1
        return self.graph.update_obstacles()

    # ------------------------------------------------------------------ planning
    def start_leg(self, key: str, label: str, target: Tuple[float, float],
                  auv_xy: Tuple[float, float], t: float, reason: str) -> PlanRecord:
        """Fresh A* for a new leg, plus LPA* initialisation (reverse search rooted at the target)."""
        self.leg_key, self.leg_label, self.leg_target = key, label, (float(target[0]), float(target[1]))
        self.root = self.nearest_free_node(*target)
        self.auv_node = self.vehicle_vertex(auv_xy)
        self.invalidated_route_pts, self.invalidated_at = [], None
        self.lpa = None
        self.route, self.route_cost_j, self.route_kind = [], INF, "none"
        self.leg_unreachable = False

        if self.root is None or self.auv_node is None:
            self.leg_unreachable = True
            rec = PlanRecord("A*", reason, t, 0, INF, 0.0, False)
            self.last_plan = rec
            return rec

        res = self.astar.plan(self.auv_node, self.root)
        self.n_astar += 1
        # LPA* initial search (rooted at the target) – needed to support incremental replanning
        self.lpa = LPAStarPlanner(self.reverse_view, heuristic_type="euclidean", min_cost_factor=self.h_factor)
        lres = self.lpa.plan_initial(self.root, self.auv_node)
        match = (res.success == lres.success) and (
            not res.success or math.isclose(res.cost, lres.cost, rel_tol=1e-9, abs_tol=1e-6))

        if res.success:
            self.route = list(res.path)
            self.route_cost_j = res.cost
            self.route_kind = "astar"
            self.plan_polyline = self.route_points()
        else:
            self.leg_unreachable = True
        rec = PlanRecord(
            algorithm="A*", reason=reason, t=t, expanded=res.expanded_nodes, cost_j=res.cost,
            runtime_ms=res.runtime_sec * 1e3, success=res.success, explored=list(res.expanded_list),
            reference_astar_expanded=None, cost_matches_reference=match, route_changed=True,
        )
        self.last_plan = rec
        return rec

    def _route_is_valid(self, route: List[Node]) -> Tuple[bool, int]:
        bad = sum(1 for n in route if self.graph.is_blocked(n))
        if bad:
            return False, bad
        for a, b in zip(route[:-1], route[1:]):
            if self.graph.get_cost(a, b) == INF:
                return False, 1
        return True, 0

    def on_graph_changed(self, changed_fwd: list, t: float, reason: str,
                         auv_xy: Tuple[float, float], display: bool = True) -> Optional[PlanRecord]:
        """LPA* incremental replan after edge-cost changes. Returns a record (or None if no leg)."""
        if self.lpa is None or self.leg_target is None:
            return None
        # The target vertex itself became blocked -> the LPA* root must change (new search)
        if self.root is None or self.graph.is_blocked(self.root):
            old_pts = [self.node_xy(n) for n in self.route]
            valid, _ = self._route_is_valid(self.route)
            rec = self.start_leg(self.leg_key, self.leg_label, self.leg_target, auv_xy, t,
                                 reason + " (leg target vertex blocked -> new A* root)")
            if not valid and old_pts:
                self.invalidated_route_pts, self.invalidated_at = old_pts, t
                rec.route_invalidated = True
            return rec
        if not changed_fwd:
            return None

        old_route = list(self.route)
        old_pts = [self.node_xy(n) for n in old_route]
        valid, _ = self._route_is_valid(old_route)

        node = self.vehicle_vertex(auv_xy)
        if node is None:
            self.leg_unreachable = True
            return None
        t0 = time.perf_counter()
        # Keep the LPA* goal at the vehicle's vertex, then process the changed edges incrementally
        if node != self.lpa.goal:
            self.lpa.set_goal(node)
        self.auv_node = node
        res = self.lpa.replan_incremental(ReversedGraphView.reverse_changed_edges(changed_fwd))
        runtime_ms = (time.perf_counter() - t0) * 1e3
        self.n_lpa += 1

        ref = self.astar.plan(node, self.root)      # reference only (diagnostic comparison)
        match = (ref.success == res.success) and (
            not res.success or math.isclose(ref.cost, res.cost, rel_tol=1e-9, abs_tol=1e-6))

        new_route = list(reversed(res.path)) if res.success else []
        route_changed = new_route != old_route[old_route.index(node):] if node in old_route else True
        if res.success:
            self.route = new_route
            self.route_cost_j = res.cost
            if route_changed:
                self.route_kind = "lpa"
                self.plan_polyline = self.route_points()
            self.leg_unreachable = False
        else:
            self.route, self.route_cost_j = [], INF
            self.leg_unreachable = True
        if not valid and old_pts:
            self.invalidated_route_pts = old_pts
            self.invalidated_at = t

        rec = PlanRecord(
            algorithm="LPA*", reason=reason, t=t, expanded=res.expanded_nodes, cost_j=res.cost,
            runtime_ms=runtime_ms, success=res.success, affected_vertices=res.affected_vertices,
            changed_edges=len(changed_fwd), reference_astar_expanded=ref.expanded_nodes,
            reference_astar_cost_j=ref.cost, cost_matches_reference=match,
            route_invalidated=not valid, route_changed=route_changed, explored=list(res.expanded_list),
        )
        # Global cost-model refreshes that leave the route unchanged are counted but do not
        # replace the displayed (structural) planning event.
        if display or route_changed or not valid or not res.success:
            self.last_plan = rec
        self.last_record = rec
        return rec

    def update_position(self, auv_xy: Tuple[float, float]) -> None:
        """Track the vehicle's vertex; re-extract the route from LPA* only if it left the route."""
        if self.lpa is None:
            return
        node = self.vehicle_vertex(auv_xy)
        if node is not None and (not self.visited or self.visited[-1] != node):
            if len(self.visited) >= 2 and self.visited[-2] == node:
                self.visited.pop()            # A -> B -> A bounce near an edge midpoint: not real progress
            else:
                self.visited.append(node)
                self.visited = self.visited[-400:]
        if node is None or node == self.auv_node:
            return
        self.auv_node = node
        if node in self.route:
            # Suffix of an optimal path is optimal (graph unchanged) -> trim
            self.route = self.route[self.route.index(node):]
            self.route_cost_j = self.lpa.g[node]
            return
        res = self.lpa.set_goal(node)
        if res.success:
            self.route = list(reversed(res.path))
            self.route_cost_j = res.cost
            # plan_polyline is intentionally NOT reset here: tracking error is measured against the
            # route as last planned (A* / LPA*), not against a re-anchored suffix.
            self.leg_unreachable = False
        else:
            self.route, self.route_cost_j = [], INF
            self.leg_unreachable = True

    # ------------------------------------------------------------------ route geometry
    def route_points(self) -> List[Tuple[float, float]]:
        pts = [self.node_xy(n) for n in self.route]
        if pts and self.leg_target is not None and self.root is not None:
            tgt_node = self.graph.world_to_grid(*self.leg_target)
            if tgt_node == self.root and not self.graph.is_blocked(tgt_node):
                pts[-1] = self.leg_target   # finish exactly on the waypoint / dock
        return pts

    @staticmethod
    def _project(p, a, b):
        ax, ay = a
        bx, by = b
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        if L2 < 1e-12:
            return 0.0, math.hypot(p[0] - ax, p[1] - ay)
        s = max(0.0, min(1.0, ((p[0] - ax) * vx + (p[1] - ay) * vy) / L2))
        qx, qy = ax + s * vx, ay + s * vy
        return s, math.hypot(p[0] - qx, p[1] - qy)

    def lookahead(self, pos: Tuple[float, float], distance: float) -> Optional[Tuple[float, float]]:
        pts = self.route_points()
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0]
        best_i, best_s, best_d = 0, 0.0, INF
        for i in range(min(len(pts) - 1, 4)):
            s, d = self._project(pos, pts[i], pts[i + 1])
            if d < best_d:
                best_i, best_s, best_d = i, s, d
        remaining = distance
        i, s = best_i, best_s
        while i < len(pts) - 1:
            a, b = pts[i], pts[i + 1]
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            left = seg * (1.0 - s)
            if left >= remaining and seg > 1e-9:
                f = s + remaining / seg
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            remaining -= left
            i, s = i + 1, 0.0
        return pts[-1]

    def graph_position(self, pos: Tuple[float, float]) -> Optional[dict]:
        """Where the vehicle is *in graph terms*: the route edge closest to its actual position and the
        fraction along it (projection of the real position; no simulated motion is altered)."""
        nodes = list(self.route)
        if len(self.visited) >= 2 and nodes and self.visited[-1] == nodes[0]:
            prev = self.visited[-2]
            if self.is_lattice_edge(prev, nodes[0]):
                nodes = [prev] + nodes          # include the edge the vehicle is finishing
        if len(nodes) < 2:
            return None
        best = None
        for i in range(min(len(nodes) - 1, 4)):
            a, b = self.node_xy(nodes[i]), self.node_xy(nodes[i + 1])
            f, d = self._project(pos, a, b)
            if best is None or d < best[2] - 1e-9:
                best = (i, f, d)
        i, f, d = best
        a, b = nodes[i], nodes[i + 1]
        (ax, ay), (bx, by) = self.node_xy(a), self.node_xy(b)
        return {"from": a, "to": b, "frac": f, "offset": d, "x": ax + f * (bx - ax), "y": ay + f * (by - ay)}

    def cross_track_error(self, pos: Tuple[float, float]) -> Optional[float]:
        pts = self.plan_polyline or self.route_points()
        if len(pts) < 2:
            return None
        return min(self._project(pos, pts[i], pts[i + 1])[1] for i in range(len(pts) - 1))

    # ------------------------------------------------------------------ export
    def topology(self) -> dict:
        W, H = self.width, self.height
        edges = []
        for gy in range(H):
            for gx in range(W):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        edges.append([gy * W + gx, ny * W + nx])
        c = self.world_cfg
        return {"W": W, "H": H, "x0": c.x_min, "y0": c.y_min, "cell": self.cell, "edges": edges}

    def blocked_state(self, edges: List[List[int]]) -> Tuple[List[int], List[int]]:
        key = (len(self.graph.blocked_nodes), self._graph_rev)
        if self._blocked_cache is not None and self._blocked_cache[0] == key:
            return self._blocked_cache[1]
        res = self._compute_blocked_state(edges)
        self._blocked_cache = (key, res)
        return res

    def _compute_blocked_state(self, edges: List[List[int]]) -> Tuple[List[int], List[int]]:
        W = self.width
        blocked_nodes = sorted(n[1] * W + n[0] for n in self.graph.blocked_nodes)
        blocked_edges = []
        for k, (a, b) in enumerate(edges):
            u = (a % W, a // W)
            v = (b % W, b // W)
            if self.graph.get_cost(u, v) == INF or self.graph.get_cost(v, u) == INF:
                blocked_edges.append(k)
        return blocked_nodes, blocked_edges
