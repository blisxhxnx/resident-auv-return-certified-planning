"""Computation of achievable wrench polytope using ConvexHull."""

from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
from scipy.spatial import ConvexHull


@dataclass
class WrenchPolytope:
    """Achievable wrench set W(theta) = { B @ diag(theta) @ u : |u_i| <= u_max }."""
    theta: np.ndarray                   # Health vector [th1, th2, th3, th4]
    vertices_3d: np.ndarray             # (N_vert, 3) 3D wrench vertices [tau_X, tau_Y, tau_N]
    planar_hull_vertices: np.ndarray    # (K, 2) 2D convex hull ordered vertices in (tau_X, tau_Y)
    max_surge: float                    # Max pure positive surge force (N)
    max_sway: float                     # Max pure positive sway force (N)
    max_yaw_moment: float               # Max pure positive yaw moment (N*m)
    area_planar: float                  # Area of achievable planar force envelope (N^2)


def compute_wrench_polytope(
    B: np.ndarray,
    theta: np.ndarray,
    u_max: float = 35.0,
) -> WrenchPolytope:
    """Compute the achievable wrench polytope for given allocation matrix B and health theta."""
    th_safe = np.clip(np.array(theta, dtype=float), 0.0, 1.0)
    
    # Generate all 2^4 = 16 vertices of the input control hypercube [-u_max, u_max]^4
    cube_coords = list(itertools.product([-u_max, u_max], repeat=4))
    U_vertices = np.array(cube_coords, dtype=float)  # (16, 4)
    
    # Transform vertices into wrench space: tau = B @ diag(theta) @ u
    # (16, 4) * theta -> effective control for each vertex
    eff_U = U_vertices * th_safe  # (16, 4)
    tau_vertices_3d = (B @ eff_U.T).T  # (16, 3)
    
    # Project into planar (tau_X, tau_Y) force space
    planar_points = tau_vertices_3d[:, :2]
    
    # Compute 2D Convex Hull
    hull_2d = ConvexHull(planar_points)
    ordered_hull_pts = planar_points[hull_2d.vertices]
    area = float(hull_2d.volume)  # In 2D, scipy ConvexHull.volume is the polygon area
    
    max_surge = float(np.max(tau_vertices_3d[:, 0]))
    max_sway = float(np.max(tau_vertices_3d[:, 1]))
    max_yaw = float(np.max(tau_vertices_3d[:, 2]))
    
    return WrenchPolytope(
        theta=th_safe,
        vertices_3d=tau_vertices_3d,
        planar_hull_vertices=ordered_hull_pts,
        max_surge=max_surge,
        max_sway=max_sway,
        max_yaw_moment=max_yaw,
        area_planar=area,
    )
