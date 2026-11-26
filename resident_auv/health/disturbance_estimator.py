"""Online subsea ocean current and environmental disturbance wrench estimator."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class DisturbanceConfig:
    """Parameters for online current and disturbance observer."""
    lpf_gain: float = 0.08              # Low-pass filter smoothing gain
    current_bound_max: float = 0.8      # Maximum anticipated current speed (m/s)
    current_init_x: float = 0.0         # Initial belief of current X (m/s)
    current_init_y: float = 0.0         # Initial belief of current Y (m/s)


class DisturbanceEstimator:
    """Estimates subsea current vector [V_cx, V_cy] and unmodeled disturbance forces from sensor residuals."""

    def __init__(self, config: DisturbanceConfig | None = None):
        self.config = config or DisturbanceConfig()
        
        # Inertial frame estimated current vector [V_cx, V_cy]
        self._estimated_current = np.array([
            self.config.current_init_x,
            self.config.current_init_y,
        ], dtype=float)
        
        # Estimated unmodeled disturbance wrench in body frame [tau_dx, tau_dy, tau_dn]
        self._estimated_dist_wrench = np.zeros(3, dtype=float)

    @property
    def current_estimate(self) -> np.ndarray:
        """Estimated inertial current [V_cx, V_cy] in m/s."""
        return self._estimated_current.copy()

    @property
    def current_speed(self) -> float:
        return float(np.linalg.norm(self._estimated_current))

    @property
    def disturbance_wrench(self) -> np.ndarray:
        """Estimated body disturbance wrench [tau_dx, tau_dy, tau_dn] in N, N, N*m."""
        return self._estimated_dist_wrench.copy()

    def update(
        self,
        measured_vel: np.ndarray,
        measured_accel: np.ndarray,
        predicted_accel: np.ndarray,
        psi: float,
        dt: float,
    ) -> None:
        """Update current and disturbance estimates using acceleration residual.

        residual = measured_accel - predicted_accel (body frame)
        """
        residual = measured_accel - predicted_accel
        
        # Body disturbance wrench ~ M * residual
        # Low-pass filter update
        alpha = np.clip(self.config.lpf_gain * (dt / 0.1), 0.01, 0.4)
        self._estimated_dist_wrench = (1.0 - alpha) * self._estimated_dist_wrench + alpha * (residual * np.array([55.0, 65.0, 4.5]))
        
        # Transform surge/sway acceleration residual into inertial frame to estimate flow drift
        c = np.cos(psi)
        s = np.sin(psi)
        r_mat_2d = np.array([[c, -s], [s, c]])
        
        accel_inertial_res = r_mat_2d @ residual[:2]
        
        # Velocity drift proxy (integrating low-frequency acceleration mismatch against drag)
        # Using linear drag coefficient scale
        drag_scale = np.array([25.0, 40.0])
        flow_delta = (accel_inertial_res * np.array([55.0, 65.0])) / drag_scale
        
        # Leaky filter to avoid indefinite accumulation of transient sensor noise or unmodeled biases
        leak = np.clip(0.005 * (dt / 0.1), 0.001, 0.05)
        new_current = (1.0 - leak) * self._estimated_current + alpha * flow_delta
        current_speed = np.linalg.norm(new_current)
        if current_speed > self.config.current_bound_max:
            new_current = (new_current / current_speed) * self.config.current_bound_max
            
        self._estimated_current = new_current
