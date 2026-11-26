"""Ocean current vector field and simplified traversal cost modeling.

ASSUMPTIONS & DESIGN NOTES (Stage 1):
1. The current velocity field V_c(x, y) = (u(x, y), v(x, y)) is a 2D kinematic field.
2. Traversal cost is modeled using a simplified relative-velocity proxy:
   - Positive projection (tail-current) reduces energy expenditure down to a non-negative floor.
   - Negative projection (head-current) increases energy expenditure proportionally.
   - Cross-current induces lateral hydrodynamic drift, requiring thruster counteraction
     and yaw angle deviation (crab angle), adding an energetic penalty.
3. This is an engineering proxy for Stage 1 planning, NOT a full CFD or validated battery
   electrochemical model. Stage 2 will introduce higher-order hydrodynamic drag and thrust equations.
"""

import math
from typing import Tuple, List
import numpy as np

from ..config import CurrentConfig


class OceanCurrentField:
    """Represents a spatially varying 2D ocean current field."""

    def __init__(self, config: CurrentConfig = None):
        self.config = config or CurrentConfig()
        self.base_u = self.config.base_u
        self.base_v = self.config.base_v
        self.corridor_active = self.config.corridor_active
        self.jet_peak_velocity = self.config.jet_peak_velocity
        self.jet_y_center = self.config.jet_y_center
        self.jet_y_width = self.config.jet_y_width
        
        self.alpha = self.config.alpha_favorable
        self.beta = self.config.beta_opposing
        self.gamma = self.config.gamma_cross
        self.min_cost_factor = self.config.min_cost_factor

    def get_velocity_at(self, x: float, y: float) -> Tuple[float, float]:
        """Compute current velocity vector (u, v) in m/s at world coordinate (x, y)."""
        u = self.base_u
        v = self.base_v

        if self.corridor_active:
            # Gaussian jet stream centered around pipeline corridor
            dy = y - self.jet_y_center
            jet_factor = math.exp(-0.5 * (dy / (self.jet_y_width / 2.0)) ** 2)
            u += self.jet_peak_velocity * jet_factor
            # Slight meandering/eddy wave
            v += 0.2 * self.jet_peak_velocity * math.sin(0.2 * x) * jet_factor

        return (u, v)

    def compute_edge_cost(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Calculate effective traversal cost for moving from p1 to p2 through ocean current.
        
        Parameters:
            p1: Starting coordinate (x1, y1)
            p2: Ending coordinate (x2, y2)
            
        Returns:
            Strictly positive effective traversal cost.
        """
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return 0.0

        # Unit direction of vehicle motion
        ux = dx / dist
        uy = dy / dist

        # Current vector sampled at edge midpoint
        mx = (p1[0] + p2[0]) * 0.5
        my = (p1[1] + p2[1]) * 0.5
        cu, cv = self.get_velocity_at(mx, my)

        # Longitudinal (along-track) current velocity component
        v_along = cu * ux + cv * uy

        # Lateral (cross-track) current velocity component
        v_cross = abs(cu * uy - cv * ux)

        # Modulation factor based on direction
        if v_along >= 0.0:
            # Favorable current (aids forward motion)
            along_cost_mod = 1.0 - self.alpha * min(v_along, 1.5)
        else:
            # Opposing current (head-current penalty)
            along_cost_mod = 1.0 + self.beta * min(abs(v_along), 2.0)

        cross_cost_mod = self.gamma * min(v_cross, 1.5)

        total_factor = max(self.min_cost_factor, along_cost_mod + cross_cost_mod)
        return dist * total_factor

    def shift_current(self, angle_rad: float, speed_multiplier: float = 1.0):
        """Rotate base current by angle_rad and scale magnitude (simulating storm or tide shift)."""
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        u_new = (self.base_u * cos_a - self.base_v * sin_a) * speed_multiplier
        v_new = (self.base_u * sin_a + self.base_v * cos_a) * speed_multiplier
        self.base_u = u_new
        self.base_v = v_new
        self.jet_peak_velocity *= speed_multiplier

    def sample_grid_vectors(self, x_range: Tuple[float, float], y_range: Tuple[float, float], step: float = 4.0):
        """Generate grid points and current vectors for quiver plotting and 3D visual lines."""
        xs = np.arange(x_range[0] + 1.0, x_range[1], step)
        ys = np.arange(y_range[0] + 1.0, y_range[1], step)
        pts = []
        vectors = []
        for x in xs:
            for y in ys:
                u, v = self.get_velocity_at(float(x), float(y))
                pts.append((float(x), float(y)))
                vectors.append((u, v))
        return pts, vectors
