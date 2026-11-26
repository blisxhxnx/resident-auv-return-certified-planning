"""Thruster allocation, geometry, and hidden actuator effectiveness."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ThrusterConfig:
    """Configuration for planar 4-thruster system."""
    num_thrusters: int = 4
    u_max: float = 35.0        # Maximum individual thruster force (N)
    u_min: float = -35.0       # Minimum individual thruster force (N)
    
    # Thruster positions [x, y] in body frame (m)
    positions: list[tuple[float, float]] = field(
        default_factory=lambda: [
            (0.35, 0.22),     # T1: Front Starboard
            (0.35, -0.22),    # T2: Front Port
            (-0.35, 0.22),    # T3: Aft Starboard
            (-0.35, -0.22),   # T4: Aft Port
        ]
    )
    
    # Thruster thrust angles (radians relative to body +x axis)
    # T1 pushes forward-right (+45 deg), T2 forward-left (-45 deg),
    # T3 aft-right (+135 deg), T4 aft-left (-135 deg)
    angles: list[float] = field(
        default_factory=lambda: [
            np.pi / 4.0,       # T1: +45 deg
            -np.pi / 4.0,      # T2: -45 deg
            3.0 * np.pi / 4.0, # T3: +135 deg
            -3.0 * np.pi / 4.0 # T4: -135 deg
        ]
    )


class ThrusterSystem:
    """Manages thruster geometry, allocation matrix B, and true actuator output."""

    def __init__(self, config: ThrusterConfig | None = None):
        self.config = config or ThrusterConfig()
        self.num_thrusters = self.config.num_thrusters
        self.u_max = self.config.u_max
        self.u_min = self.config.u_min
        
        # Build 3x4 thruster allocation matrix B
        # tau = [tau_surge, tau_sway, tau_yaw]^T = B @ u
        b_cols = []
        for (x, y), alpha in zip(self.config.positions, self.config.angles):
            fx = np.cos(alpha)
            fy = np.sin(alpha)
            mz = x * fy - y * fx
            b_cols.append([fx, fy, mz])
            
        self._B = np.array(b_cols, dtype=float).T  # 3 x 4
        self._B_pinv = np.linalg.pinv(self._B)      # 4 x 3
        
        # Ground-truth effectiveness theta_true in [0, 1]^4 (HIDDEN FROM PLANNER)
        self._theta_true = np.ones(self.num_thrusters, dtype=float)

    @property
    def allocation_matrix(self) -> np.ndarray:
        """3x4 matrix mapping thruster forces u to body wrench [tau_X, tau_Y, tau_N]."""
        return self._B.copy()

    @property
    def pinv_allocation(self) -> np.ndarray:
        """Moore-Penrose pseudoinverse of B (4x3)."""
        return self._B_pinv.copy()

    @property
    def true_health(self) -> np.ndarray:
        """Ground-truth actuator effectiveness vector (SIMULATOR GROUND TRUTH ONLY)."""
        return self._theta_true.copy()

    def set_true_health(self, theta: np.ndarray | list[float]) -> None:
        """Set ground truth effectiveness (simulator use only)."""
        self._theta_true = np.clip(np.array(theta, dtype=float), 0.0, 1.0)

    def allocate(
        self,
        tau_cmd: np.ndarray,
        theta_hat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute commanded thruster forces u from desired body wrench.

        If theta_hat is provided (health-aware allocation), scales commands to
        compensate for degraded thrusters while respecting saturation.
        """
        if theta_hat is not None:
            # Weighted pseudoinverse: scale inverse by safe health estimate
            th_safe = np.clip(theta_hat, 0.05, 1.0)
            w_inv = np.diag(1.0 / th_safe)
            # tau = B @ diag(th) @ u  => u = diag(th)^-1 @ B_pinv @ tau
            u = w_inv @ self._B_pinv @ tau_cmd
        else:
            u = self._B_pinv @ tau_cmd
            
        return np.clip(u, self.u_min, self.u_max)

    def compute_actual_wrench(self, u_cmd: np.ndarray) -> np.ndarray:
        """Compute actual wrench produced by physical thrusters using hidden theta_true.

        tau_actual = B @ diag(theta_true) @ u_clipped
        """
        u_clipped = np.clip(u_cmd, self.u_min, self.u_max)
        u_effective = self._theta_true * u_clipped
        return self._B @ u_effective

    def compute_nominal_wrench(self, u_cmd: np.ndarray) -> np.ndarray:
        """Compute nominal wrench assuming 100% healthy thrusters."""
        u_clipped = np.clip(u_cmd, self.u_min, self.u_max)
        return self._B @ u_clipped

    def compute_wrench_with_health(self, u_cmd: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Compute wrench for an arbitrary health vector theta."""
        u_clipped = np.clip(u_cmd, self.u_min, self.u_max)
        return self._B @ (theta * u_clipped)
