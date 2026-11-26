"""Planar 3-DOF Autonomous Underwater Vehicle (AUV) dynamics in Fossen formulation."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AUVState:
    """State vector of the 3-DOF AUV."""
    x: float = 0.0          # Inertial position X (m)
    y: float = 0.0          # Inertial position Y (m)
    psi: float = 0.0        # Heading angle (rad), wrapped to [-pi, pi]
    u: float = 0.0          # Surge velocity (m/s)
    v: float = 0.0          # Sway velocity (m/s)
    r: float = 0.0          # Yaw rate (rad/s)
    udot: float = 0.0       # Surge acceleration (m/s^2)
    vdot: float = 0.0       # Sway acceleration (m/s^2)
    rdot: float = 0.0       # Yaw acceleration (rad/s^2)

    def to_array(self) -> np.ndarray:
        """Return [x, y, psi, u, v, r]."""
        return np.array([self.x, self.y, self.psi, self.u, self.v, self.r], dtype=float)

    def pose(self) -> np.ndarray:
        """Return [x, y, psi]."""
        return np.array([self.x, self.y, self.psi], dtype=float)

    def velocity(self) -> np.ndarray:
        """Return [u, v, r]."""
        return np.array([self.u, self.v, self.r], dtype=float)

    def acceleration(self) -> np.ndarray:
        """Return [udot, vdot, rdot]."""
        return np.array([self.udot, self.vdot, self.rdot], dtype=float)

    @classmethod
    def from_array(cls, arr: np.ndarray, acc: np.ndarray | None = None) -> AUVState:
        acc = acc if acc is not None else np.zeros(3)
        return cls(
            x=float(arr[0]),
            y=float(arr[1]),
            psi=float(_wrap_angle(arr[2])),
            u=float(arr[3]),
            v=float(arr[4]),
            r=float(arr[5]),
            udot=float(acc[0]),
            vdot=float(acc[1]),
            rdot=float(acc[2]),
        )


def _wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class AUV3DOFDynamics:
    """Fossen 3-DOF planar hydrodynamic equations of motion.

    Coordinate conventions:
    - Inertial frame: NED-style planar (x East/North, y North/East, z down)
    - Body frame: x forward (surge), y starboard (sway), z downward (yaw rate r around z)
    """
    mass: float = 35.0             # Vehicle dry mass (kg)
    Iz: float = 2.5                # Moment of inertia around z-axis (kg*m^2)
    radius: float = 0.8            # Effective collision radius (m)
    
    # Added mass coefficients (kg, kg, kg*m^2)
    X_udot: float = -20.0          # Added mass surge
    Y_vdot: float = -30.0          # Added mass sway
    N_rdot: float = -2.0           # Added mass yaw
    
    # Linear damping coefficients
    X_u: float = 25.0              # Surge linear drag (N/(m/s))
    Y_v: float = 40.0              # Sway linear drag (N/(m/s))
    N_r: float = 8.0               # Yaw linear drag (N*m/(rad/s))
    
    # Quadratic damping coefficients
    X_u_abs: float = 35.0          # Surge quadratic drag (N/(m/s)^2)
    Y_v_abs: float = 60.0          # Sway quadratic drag (N/(m/s)^2)
    N_r_abs: float = 10.0          # Yaw quadratic drag (N*m/(rad/s)^2)

    # Cached matrices
    _M: np.ndarray = field(init=False)
    _M_inv: np.ndarray = field(init=False)

    def __post_init__(self):
        # Total mass matrix M = M_RB + M_A
        m_x = self.mass - self.X_udot
        m_y = self.mass - self.Y_vdot
        i_z = self.Iz - self.N_rdot
        self._M = np.diag([m_x, m_y, i_z])
        self._M_inv = np.diag([1.0 / m_x, 1.0 / m_y, 1.0 / i_z])

    @property
    def total_mass_matrix(self) -> np.ndarray:
        return self._M.copy()

    @property
    def inv_mass_matrix(self) -> np.ndarray:
        return self._M_inv.copy()

    def coriolis_matrix(self, nu_r: np.ndarray) -> np.ndarray:
        """Coriolis & centripetal matrix C(nu_r) evaluated at relative velocity."""
        u_r, v_r, _ = nu_r
        m_x = self._M[0, 0]
        m_y = self._M[1, 1]
        return np.array([
            [0.0, 0.0, -m_y * v_r],
            [0.0, 0.0,  m_x * u_r],
            [m_y * v_r, -m_x * u_r, 0.0]
        ], dtype=float)

    def damping_matrix(self, nu_r: np.ndarray) -> np.ndarray:
        """Total damping matrix D(nu_r) = D_lin + D_quad(|nu_r|)."""
        u_r, v_r, r = nu_r
        d_11 = self.X_u + self.X_u_abs * abs(u_r)
        d_22 = self.Y_v + self.Y_v_abs * abs(v_r)
        d_33 = self.N_r + self.N_r_abs * abs(r)
        return np.diag([d_11, d_22, d_33])

    def rotation_matrix(self, psi: float) -> np.ndarray:
        """Rotation from body to inertial frame R(psi)."""
        c = np.cos(psi)
        s = np.sin(psi)
        return np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=float)

    def current_in_body(self, current_inertial: np.ndarray, psi: float) -> np.ndarray:
        """Transform inertial ocean current [V_cx, V_cy] to body-frame [u_c, v_c, 0]."""
        c = np.cos(psi)
        s = np.sin(psi)
        u_c = current_inertial[0] * c + current_inertial[1] * s
        v_c = -current_inertial[0] * s + current_inertial[1] * c
        return np.array([u_c, v_c, 0.0], dtype=float)

    def acceleration(
        self,
        nu: np.ndarray,
        psi: float,
        tau_thrust: np.ndarray,
        current_inertial: np.ndarray,
        tau_dist_body: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute acceleration nu_dot from current state and forces.

        M * nu_dot + C(nu_r)*nu_r + D(nu_r)*nu_r = tau_thrust + tau_dist_body
        """
        nu_c = self.current_in_body(current_inertial, psi)
        # Enforce realistic hydrodynamic velocity bounds to prevent numerical instability
        nu_r = np.clip(nu - nu_c, [-3.0, -2.5, -3.0], [4.0, 2.5, 3.0])
        
        c_mat = self.coriolis_matrix(nu_r)
        d_mat = self.damping_matrix(nu_r)
        
        c_term = c_mat @ nu_r
        d_term = d_mat @ nu_r
        
        tau_total = tau_thrust.copy()
        if tau_dist_body is not None:
            tau_total += tau_dist_body
            
        rhs = tau_total - c_term - d_term
        return self._M_inv @ rhs

    def derivatives(
        self,
        state_vec: np.ndarray,
        tau_thrust: np.ndarray,
        current_inertial: np.ndarray,
        tau_dist_body: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute state derivative [dx, dy, dpsi, du, dv, dr] and acceleration [udot, vdot, rdot]."""
        _, _, psi, u, v, r = state_vec
        nu = np.array([u, v, r], dtype=float)
        
        nu_dot = self.acceleration(nu, psi, tau_thrust, current_inertial, tau_dist_body)
        
        # Kinematics
        c = np.cos(psi)
        s = np.sin(psi)
        x_dot = u * c - v * s
        y_dot = u * s + v * c
        psi_dot = r
        
        dstate = np.array([x_dot, y_dot, psi_dot, nu_dot[0], nu_dot[1], nu_dot[2]], dtype=float)
        return dstate, nu_dot

    def step_rk4(
        self,
        state: AUVState,
        tau_thrust: np.ndarray,
        current_inertial: np.ndarray,
        dt: float,
        tau_dist_body: np.ndarray | None = None,
    ) -> AUVState:
        """Integrate equations of motion forward by dt using Runge-Kutta 4th order."""
        s0 = state.to_array()
        
        k1, a1 = self.derivatives(s0, tau_thrust, current_inertial, tau_dist_body)
        
        s1 = s0 + 0.5 * dt * k1
        s1[2] = _wrap_angle(s1[2])
        k2, _ = self.derivatives(s1, tau_thrust, current_inertial, tau_dist_body)
        
        s2 = s0 + 0.5 * dt * k2
        s2[2] = _wrap_angle(s2[2])
        k3, _ = self.derivatives(s2, tau_thrust, current_inertial, tau_dist_body)
        
        s3 = s0 + dt * k3
        s3[2] = _wrap_angle(s3[2])
        k4, _ = self.derivatives(s3, tau_thrust, current_inertial, tau_dist_body)
        
        s_next = s0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s_next[2] = _wrap_angle(s_next[2])
        s_next[3] = float(np.clip(s_next[3], -3.0, 4.0))
        s_next[4] = float(np.clip(s_next[4], -2.5, 2.5))
        s_next[5] = float(np.clip(s_next[5], -3.0, 3.0))
        
        # Final acceleration evaluated at new state
        _, a_next = self.derivatives(s_next, tau_thrust, current_inertial, tau_dist_body)
        
        return AUVState.from_array(s_next, a_next)
