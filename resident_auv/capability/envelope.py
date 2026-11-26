"""Health-conditioned acceleration capability envelope and directional evasion authority."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull

from resident_auv.health.particle_filter import HealthBelief
from resident_auv.sim.dynamics import AUV3DOFDynamics
from resident_auv.sim.thrusters import ThrusterSystem
from .wrench_set import compute_wrench_polytope, WrenchPolytope


@dataclass
class DirectionalLimits:
    """Maximum achievable acceleration and velocity limits conditioned on health."""
    a_surge_max: float                  # Max forward acceleration (m/s^2)
    a_surge_min: float                  # Max reverse acceleration (negative m/s^2)
    a_sway_max: float                   # Max sway acceleration (m/s^2)
    a_yaw_max: float                    # Max yaw angular acceleration (rad/s^2)
    a_evade: float                      # Conservative omnidirectional/lateral evasion acceleration (m/s^2)
    v_cruise_max: float                 # Estimated sustainable cruise velocity (m/s)


class CapabilityEnvelope:
    """Computes the conservative acceleration envelope from the current health belief."""

    def __init__(
        self,
        dynamics: AUV3DOFDynamics | None = None,
        thrusters: ThrusterSystem | None = None,
        u_max: float = 35.0,
    ):
        self.dynamics = dynamics or AUV3DOFDynamics()
        self.thrusters = thrusters or ThrusterSystem()
        self.u_max = u_max
        self.B = self.thrusters.allocation_matrix
        
        # Vehicle mass properties
        self.m_x = self.dynamics.total_mass_matrix[0, 0]
        self.m_y = self.dynamics.total_mass_matrix[1, 1]
        self.i_z = self.dynamics.total_mass_matrix[2, 2]

        self._cached_key = None
        self._cached_result = None

    def compute_envelope(
        self,
        belief: HealthBelief | None = None,
        deterministic_theta: np.ndarray | None = None,
        use_conservative_percentile: bool = True,
    ) -> tuple[WrenchPolytope, DirectionalLimits, np.ndarray]:
        """Compute the wrench polytope, directional acceleration limits, and 2D acceleration hull.

        Args:
            belief: HealthBelief containing percentiles and mean
            deterministic_theta: Optional explicit theta vector
            use_conservative_percentile: If True, uses the 5th percentile theta for chance-constrained safety
        """
        if deterministic_theta is not None:
            theta_eval = np.clip(deterministic_theta, 0.05, 1.0)
        elif belief is not None:
            if use_conservative_percentile:
                # 5th percentile is a conservative chance-constrained estimate
                theta_eval = np.clip(belief.percentile_05, 0.05, 1.0)
            else:
                theta_eval = np.clip(belief.mean, 0.05, 1.0)
        else:
            theta_eval = np.ones(4)

        cache_key = tuple(np.round(theta_eval, 3))
        if self._cached_key == cache_key and self._cached_result is not None:
            return self._cached_result

        # 1. Compute achievable wrench polytope
        poly = compute_wrench_polytope(self.B, theta_eval, self.u_max)
        
        # 2. Convert planar wrench vertices to acceleration vertices [a_x, a_y]
        accel_planar_pts = np.column_stack([
            poly.vertices_3d[:, 0] / self.m_x,
            poly.vertices_3d[:, 1] / self.m_y,
        ])
        
        hull_accel = ConvexHull(accel_planar_pts)
        ordered_accel_hull = accel_planar_pts[hull_accel.vertices]
        
        # Directional acceleration limits
        a_surge_max = float(np.max(accel_planar_pts[:, 0]))
        a_surge_min = float(np.min(accel_planar_pts[:, 0]))
        a_sway_max = float(np.max(np.abs(accel_planar_pts[:, 1])))
        a_yaw_max = float(poly.max_yaw_moment / self.i_z)
        
        # Conservative lateral/evasion acceleration
        # In obstacle avoidance, evasion authority is limited by sway acceleration and braking surge
        a_evade = max(0.08, min(abs(a_surge_min), a_sway_max) * 0.75)
        
        # Sustainable cruise velocity (where thrust balances drag: tau_surge = X_u * v + X_u_abs * v^2)
        # 35 * v^2 + 25 * v - tau_surge_max = 0
        a_coef = self.dynamics.X_u_abs
        b_coef = self.dynamics.X_u
        c_coef = -0.7 * poly.max_surge  # Assume 70% max thrust for cruising
        v_cruise = (-b_coef + np.sqrt(b_coef**2 - 4.0 * a_coef * c_coef)) / (2.0 * a_coef)
        v_cruise_max = float(np.clip(v_cruise, 0.2, 1.8))
        
        limits = DirectionalLimits(
            a_surge_max=a_surge_max,
            a_surge_min=a_surge_min,
            a_sway_max=a_sway_max,
            a_yaw_max=a_yaw_max,
            a_evade=a_evade,
            v_cruise_max=v_cruise_max,
        )
        
        res = (poly, limits, ordered_accel_hull)
        self._cached_key = cache_key
        self._cached_result = res
        return res
