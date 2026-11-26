"""Health-belief-conditioned adaptive safety distance computation."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.health.particle_filter import HealthBelief


@dataclass
class SafetyMarginConfig:
    """Parameters for computing dynamic obstacle clearance."""
    r_vehicle: float = 0.8              # Bounding collision radius of the AUV (m)
    r_obstacle_default: float = 1.5     # Default obstacle radius (m)
    k_sigma: float = 1.2                # Multiplier on health belief uncertainty std
    a_evade_min: float = 0.05           # Numerical floor for evasion acceleration (m/s^2)
    fixed_buffer_baseline: float = 1.5  # Constant safety buffer used by baseline planner (m)


class AdaptiveSafetyDistance:
    """Computes the health-dependent collision margin d_safe(b_t, v_rel).

    Formula:
    d_safe = r_vehicle + r_obstacle + (v_rel^2 / (2 * a_evade)) + k_sigma * sigma_health + tube_radius
    """

    def __init__(self, config: SafetyMarginConfig | None = None):
        self.config = config or SafetyMarginConfig()

    def compute_d_safe(
        self,
        limits: DirectionalLimits,
        v_rel: float,
        belief: HealthBelief | None = None,
        r_obstacle: float | None = None,
        tube_uncertainty: float = 0.0,
    ) -> float:
        """Compute the proposed adaptive clearance margin."""
        r_obs = r_obstacle if r_obstacle is not None else self.config.r_obstacle_default
        
        # 1. Conservative evasion acceleration from capability envelope
        a_evade = max(self.config.a_evade_min, limits.a_evade)
        
        # 2. Dynamic stopping / evasion distance
        evasion_distance = (v_rel**2) / (2.0 * a_evade)
        
        # 3. Health belief uncertainty buffer
        if belief is not None:
            # Average standard deviation across all thruster effectiveness estimates
            sigma_health = float(np.sqrt(np.mean(np.diag(belief.covariance))))
        else:
            sigma_health = 0.0
            
        health_buffer = self.config.k_sigma * sigma_health
        
        # Total health-dependent safety distance
        d_safe = (
            self.config.r_vehicle
            + r_obs
            + evasion_distance
            + health_buffer
            + tube_uncertainty
        )
        
        return float(d_safe)

    def compute_fixed_baseline_margin(
        self,
        r_obstacle: float | None = None,
    ) -> float:
        """Compute conventional constant-radius baseline margin for comparison."""
        r_obs = r_obstacle if r_obstacle is not None else self.config.r_obstacle_default
        return float(self.config.r_vehicle + r_obs + self.config.fixed_buffer_baseline)
