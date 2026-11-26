"""Health-conditioned power consumption and trajectory energy estimation."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from resident_auv.health.particle_filter import HealthBelief
from resident_auv.sim.battery import BatteryConfig
from resident_auv.sim.dynamics import AUV3DOFDynamics
from resident_auv.sim.thrusters import ThrusterSystem


@dataclass
class HealthConditionedEnergyModel:
    """Predicts energy consumption along candidate paths conditioned on uncertain health and disturbances."""

    dynamics: AUV3DOFDynamics | None = None
    thrusters: ThrusterSystem | None = None
    battery_config: BatteryConfig | None = None

    def __post_init__(self):
        self.dynamics = self.dynamics or AUV3DOFDynamics()
        self.thrusters = self.thrusters or ThrusterSystem()
        self.battery_config = self.battery_config or BatteryConfig()
        self.B_pinv = self.thrusters.pinv_allocation

    def estimate_power(
        self,
        wrench_body: np.ndarray,
        theta_eval: np.ndarray,
    ) -> float:
        """Estimate electrical power required to produce wrench_body under actuator health theta_eval.

        u = diag(theta_eval)^-1 @ B_pinv @ wrench_body
        P = P_hotel + sum_i( k * |u_i|^1.5 )
        """
        th_safe = np.clip(theta_eval, 0.05, 1.0)
        u_cmd = (1.0 / th_safe) * (self.B_pinv @ wrench_body)
        u_clamped = np.clip(u_cmd, -self.thrusters.u_max, self.thrusters.u_max)
        
        p_actuators = float(np.sum(self.battery_config.k_thrust * (np.abs(u_clamped) ** 1.5)))
        return self.battery_config.p_hotel + p_actuators

    def estimate_path_energy(
        self,
        path_points: list[tuple[float, float]] | np.ndarray,
        cruise_speed: float,
        belief: HealthBelief | None = None,
        deterministic_theta: np.ndarray | None = None,
        estimated_current: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Compute conservative estimated energy (Joules) and travel time (s) along a path.

        Accounts for degraded thruster efficiency and adverse current flow.
        """
        if deterministic_theta is not None:
            th_eval = deterministic_theta
        elif belief is not None:
            # Conservative 5th percentile
            th_eval = belief.percentile_05
        else:
            th_eval = np.ones(4)

        current = estimated_current if estimated_current is not None else np.zeros(2)
        current_speed = float(np.linalg.norm(current))
        
        pts = np.array(path_points)
        if len(pts) < 2:
            return 0.0, 0.0

        total_energy = 0.0
        total_time = 0.0
        
        for k in range(len(pts) - 1):
            p1 = pts[k]
            p2 = pts[k + 1]
            diff = p2 - p1
            dist = float(np.linalg.norm(diff))
            if dist < 1e-4:
                continue

            unit_dir = diff / dist
            
            # Flow along segment
            flow_along = float(np.dot(current, unit_dir))
            # Cross flow
            flow_cross = float(np.linalg.norm(current - flow_along * unit_dir))
            
            # Ground speed
            v_ground = max(0.15, cruise_speed + flow_along)
            dt_segment = dist / v_ground
            
            # Relative surge speed needed
            v_rel_surge = cruise_speed
            # Required surge drag force
            f_surge = self.dynamics.X_u * v_rel_surge + self.dynamics.X_u_abs * (v_rel_surge**2)
            # Required sway compensation force for cross current
            f_sway = self.dynamics.Y_v * flow_cross + self.dynamics.Y_v_abs * (flow_cross**2)
            
            wrench_req = np.array([f_surge, f_sway, 0.0])
            power_segment = self.estimate_power(wrench_req, th_eval)
            
            total_energy += power_segment * dt_segment
            total_time += dt_segment

        return total_energy, total_time
