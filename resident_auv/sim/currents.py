"""Ocean current field model with background flow, stochastic gusts, and structure wakes."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class CurrentConfig:
    """Parameters for subsea ocean current model."""
    v_base_x: float = 0.25        # Background current X component (m/s)
    v_base_y: float = 0.15        # Background current Y component (m/s)
    gust_tau: float = 8.0         # Correlation time constant for gusts (s)
    gust_sigma: float = 0.08      # Standard deviation of gusts (m/s)
    seed: int = 42                # Random seed for reproducible turbulence


class CurrentField:
    """Simulates realistic subsea ocean current with stochastic gusts and optional wake."""

    def __init__(self, config: CurrentConfig | None = None):
        self.config = config or CurrentConfig()
        self.rng = np.random.default_rng(self.config.seed)
        
        # State of the Ornstein-Uhlenbeck gust process [v_gx, v_gy]
        self._gust = np.zeros(2, dtype=float)
        
        # Base velocity vector
        self._v_base = np.array([self.config.v_base_x, self.config.v_base_y], dtype=float)
        
        # Wake parameters (downstream of static structures)
        self._structures: list[tuple[float, float, float]] = []  # [(x, y, radius)]

    @property
    def base_velocity(self) -> np.ndarray:
        return self._v_base.copy()

    def set_base_current(self, vx: float, vy: float) -> None:
        self._v_base = np.array([vx, vy], dtype=float)

    def add_wake_structure(self, x: float, y: float, radius: float = 1.5) -> None:
        """Register a subsea structure that creates a downstream wake shadow."""
        self._structures.append((float(x), float(y), float(radius)))

    def step(self, dt: float) -> None:
        """Propagate the stochastic gust process forward in time by dt."""
        tau = max(self.config.gust_tau, 0.1)
        sigma = self.config.gust_sigma
        
        # Exact discrete Ornstein-Uhlenbeck transition
        alpha = np.exp(-dt / tau)
        q = np.sqrt(max(0.0, 0.5 * tau * sigma**2 * (1.0 - alpha**2)))
        noise = self.rng.standard_normal(2)
        
        self._gust = alpha * self._gust + q * noise

    def get_current(self, x: float, y: float) -> np.ndarray:
        """Return total inertial current vector [V_cx, V_cy] at position (x, y)."""
        current = self._v_base + self._gust
        
        # Add wake deficit if downstream of any structure
        base_speed = np.linalg.norm(self._v_base)
        if base_speed > 1e-4 and self._structures:
            flow_dir = self._v_base / base_speed
            flow_perp = np.array([-flow_dir[1], flow_dir[0]])
            
            for sx, sy, s_rad in self._structures:
                dx = x - sx
                dy = y - sy
                # Along-flow distance from structure
                d_along = dx * flow_dir[0] + dy * flow_dir[1]
                # Cross-flow distance from structure
                d_cross = dx * flow_perp[0] + dy * flow_perp[1]
                
                # Downstream wake exists for d_along > 0 up to 10 radii
                if 0.0 < d_along < 10.0 * s_rad:
                    wake_width = s_rad * (1.0 + 0.3 * (d_along / s_rad))
                    wake_factor = 0.5 * np.exp(-0.5 * (d_cross / wake_width)**2) / (1.0 + 0.2 * d_along)
                    # Velocity deficit in flow direction
                    current = current - wake_factor * self._v_base
                    
        return current
