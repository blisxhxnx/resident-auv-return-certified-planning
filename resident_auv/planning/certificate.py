"""Return-feasibility certificate evaluating reachable, collision-free, energy-sufficient dock return."""

from __future__ import annotations
from dataclasses import dataclass, field
import heapq
import numpy as np

from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.capability.energy_model import HealthConditionedEnergyModel
from resident_auv.health.particle_filter import HealthBelief
from resident_auv.perception.prediction import PredictedTrajectoryTube
from resident_auv.planning.d_safe import AdaptiveSafetyDistance
from resident_auv.sim.obstacles import StaticStructure


@dataclass
class ReturnCertificateResult:
    """Structured certificate verifying dock-return feasibility under stated assumptions."""
    is_valid: bool                      # Certified return feasibility: True / False
    reason: str                         # "certified", "insufficient_energy", "dock_path_blocked", "infeasible_thrust"
    return_path: list[tuple[float, float]] = field(default_factory=list)
    return_energy_joules: float = 0.0
    remaining_energy_joules: float = 0.0
    reserve_energy_joules: float = 0.0
    energy_margin_joules: float = 0.0   # E_remaining - E_reserve - E_return
    min_predicted_clearance: float = float("inf")
    estimated_return_time_sec: float = 0.0
    stated_assumptions: list[str] = field(default_factory=lambda: [
        "Actuator health satisfies chance-constrained 5th percentile lower bound",
        "Dynamic obstacles adhere to constant-velocity prediction tubes within confidence bound",
        "Subsea current remains within estimated bound plus stochastic gust limit",
        "Vehicle follows computed return route at safe sustainable cruise velocity",
    ])

    @property
    def energy_margin_wh(self) -> float:
        return self.energy_margin_joules / 3600.0

    @property
    def return_energy_wh(self) -> float:
        return self.return_energy_joules / 3600.0


class ReturnFeasibilityCertificate:
    """Evaluates whether an AUV state retains a certified collision-free, energy-sufficient return path."""

    def __init__(
        self,
        energy_model: HealthConditionedEnergyModel | None = None,
        safety_calc: AdaptiveSafetyDistance | None = None,
        grid_resolution: float = 1.5,   # Grid spacing for return path search (m)
        margin_threshold_slack_j: float = 500.0, # Minimum positive slack required (Joules)
    ):
        self.energy_model = energy_model or HealthConditionedEnergyModel()
        self.safety_calc = safety_calc or AdaptiveSafetyDistance()
        self.grid_res = grid_resolution
        self.margin_slack = margin_threshold_slack_j

    def check_certificate(
        self,
        terminal_pos: np.ndarray | tuple[float, float],
        terminal_time: float,
        dock_pos: tuple[float, float],
        remaining_energy_j: float,
        reserve_energy_j: float,
        belief: HealthBelief | None,
        limits: DirectionalLimits,
        obstacle_tubes: list[PredictedTrajectoryTube],
        static_structures: list[StaticStructure],
        estimated_current: np.ndarray,
        v_rel_estimate: float = 0.8,
    ) -> ReturnCertificateResult:
        """Perform full certification check from candidate terminal position back to dock."""
        start_x, start_y = float(terminal_pos[0]), float(terminal_pos[1])
        dock_x, dock_y = float(dock_pos[0]), float(dock_pos[1])

        # 1. Check if vehicle capability can overcome ocean current
        current_speed = float(np.linalg.norm(estimated_current))
        m_x = self.energy_model.dynamics.total_mass_matrix[0, 0]
        max_surge_thrust = limits.a_surge_max * m_x
        a_coef = self.energy_model.dynamics.X_u_abs
        b_coef = self.energy_model.dynamics.X_u
        c_coef = -max_surge_thrust
        v_water_max = (-b_coef + np.sqrt(max(0.0, b_coef**2 - 4.0 * a_coef * c_coef))) / (2.0 * a_coef)
        if v_water_max <= current_speed * 1.05:
            return ReturnCertificateResult(
                is_valid=False,
                reason="infeasible_thrust",
                remaining_energy_joules=remaining_energy_j,
                reserve_energy_joules=reserve_energy_j,
                energy_margin_joules=remaining_energy_j - reserve_energy_j,
            )

        # 2. Compute adaptive safety clearance margin
        d_safe = self.safety_calc.compute_d_safe(
            limits=limits,
            v_rel=v_rel_estimate,
            belief=belief,
        )

        # 3. Path search from candidate position to dock (A* on subsea graph)
        path, min_clearance = self._search_return_path(
            start=(start_x, start_y),
            goal=(dock_x, dock_y),
            start_time=terminal_time,
            cruise_speed=limits.v_cruise_max,
            d_safe=d_safe,
            obstacle_tubes=obstacle_tubes,
            static_structures=static_structures,
        )

        if not path or len(path) < 2:
            return ReturnCertificateResult(
                is_valid=False,
                reason="dock_path_blocked",
                remaining_energy_joules=remaining_energy_j,
                reserve_energy_joules=reserve_energy_j,
                energy_margin_joules=remaining_energy_j - reserve_energy_j,
                min_predicted_clearance=min_clearance,
            )

        # 4. Energy model evaluation along return path
        e_return, t_return = self.energy_model.estimate_path_energy(
            path_points=path,
            cruise_speed=limits.v_cruise_max,
            belief=belief,
            estimated_current=estimated_current,
        )

        energy_margin = remaining_energy_j - reserve_energy_j - e_return
        
        # 5. Feasibility decision: margin must exceed required safety slack
        is_valid = (energy_margin >= self.margin_slack)
        reason = "certified" if is_valid else "insufficient_energy"

        return ReturnCertificateResult(
            is_valid=is_valid,
            reason=reason,
            return_path=path,
            return_energy_joules=e_return,
            remaining_energy_joules=remaining_energy_j,
            reserve_energy_joules=reserve_energy_j,
            energy_margin_joules=energy_margin,
            min_predicted_clearance=min_clearance,
            estimated_return_time_sec=t_return,
        )

    def _search_return_path(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        start_time: float,
        cruise_speed: float,
        d_safe: float,
        obstacle_tubes: list[PredictedTrajectoryTube],
        static_structures: list[StaticStructure],
    ) -> tuple[list[tuple[float, float]], float]:
        """A* grid path search from start to dock verifying static and dynamic obstacle tubes."""
        res = self.grid_res
        
        # Determine bounding search domain
        min_x = min(start[0], goal[0]) - 10.0
        max_x = max(start[0], goal[0]) + 10.0
        min_y = min(start[1], goal[1]) - 10.0
        max_y = max(start[1], goal[1]) + 10.0
        
        def to_grid(p: tuple[float, float]) -> tuple[int, int]:
            return int(round(p[0] / res)), int(round(p[1] / res))
            
        def to_world(g: tuple[int, int]) -> tuple[float, float]:
            return g[0] * res, g[1] * res

        start_node = to_grid(start)
        goal_node = to_grid(goal)

        # Priority queue: (f_score, g_score, node)
        open_set = [(np.hypot(start[0] - goal[0], start[1] - goal[1]), 0.0, start_node)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start_node: 0.0}
        
        directions = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]
        
        min_clearance_encountered = float("inf")
        found = False

        while open_set:
            _, current_g, current = heapq.heappop(open_set)
            
            if current == goal_node:
                found = True
                break

            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)
                wx, wy = to_world(neighbor)
                
                # Check domain bounds
                if not (min_x <= wx <= max_x and min_y <= wy <= max_y):
                    continue

                step_dist = np.hypot(dx * res, dy * res)
                tentative_g = current_g + step_dist
                
                # Estimated arrival time at this node
                t_arr = start_time + (tentative_g / max(cruise_speed, 0.1))
                
                # Collision check against static structures
                in_static_collision = False
                for st in static_structures:
                    if st.structure_type == "dock":
                        continue
                    d_st = np.hypot(wx - st.x, wy - st.y)
                    clearance = d_st - (0.8 + st.radius)
                    if clearance < min_clearance_encountered:
                        min_clearance_encountered = clearance
                    if clearance < 0.5:
                        in_static_collision = True
                        break
                        
                if in_static_collision:
                    continue

                # Collision check against dynamic obstacle prediction tubes within prediction window
                in_dynamic_collision = False
                for tube in obstacle_tubes:
                    t_tube_start = tube.timestamps[0]
                    t_tube_end = tube.timestamps[-1]
                    if t_tube_start <= t_arr <= t_tube_end:
                        dt_step = max(tube.timestamps[1] - tube.timestamps[0], 0.05) if len(tube.timestamps) > 1 else 0.1
                        step_idx = int(round((t_arr - t_tube_start) / dt_step))
                        obs_pos, tube_rad = tube.get_predicted_disk_at_step(step_idx)
                        d_obs = np.hypot(wx - obs_pos[0], wy - obs_pos[1])
                        clearance = d_obs - (tube_rad + d_safe)
                        if clearance < min_clearance_encountered:
                            min_clearance_encountered = clearance
                        if clearance < 0.0:
                            in_dynamic_collision = True
                            break
                            
                if in_dynamic_collision:
                    continue

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h = np.hypot(wx - goal[0], wy - goal[1])
                    f = tentative_g + h
                    heapq.heappush(open_set, (f, tentative_g, neighbor))

        if not found:
            return [], min_clearance_encountered

        # Reconstruct path
        path_nodes = [goal_node]
        curr = goal_node
        while curr in came_from:
            curr = came_from[curr]
            path_nodes.append(curr)
        path_nodes.reverse()

        path_coords = [start] + [to_world(n) for n in path_nodes[1:-1]] + [goal]
        return path_coords, min_clearance_encountered
