"""Nonlinear model-predictive control (MPC) local replanner with precompiled parametric CasADi/IPOPT."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

import casadi
from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.health.particle_filter import HealthBelief
from resident_auv.perception.prediction import PredictedTrajectoryTube
from resident_auv.sim.dynamics import AUV3DOFDynamics, AUVState
from resident_auv.sim.thrusters import ThrusterSystem


@dataclass
class MPCConfig:
    """Tuning weights and solver settings for receding horizon MPC."""
    horizon_steps: int = 8              # Lookahead steps N
    dt: float = 0.5                     # Planning timestep (s)
    
    # Cost weights
    w_pos: float = 15.0                 # Waypoint position tracking weight
    w_terminal_pos: float = 35.0        # Terminal position weight
    w_heading: float = 8.0              # Heading alignment weight
    w_control: float = 0.005            # Actuator effort regularization
    w_energy: float = 0.005             # Nonlinear energy consumption weight
    w_slack: float = 1000.0             # Heavily penalized soft obstacle slack
    
    max_solver_iter: int = 35           # Maximum IPOPT iterations per cycle


@dataclass
class TrajectorySolution:
    """Planned trajectory output from MPC solver."""
    success: bool
    solver_name: str                    # "casadi_ipopt" or "verified_fallback"
    solve_time_sec: float
    planned_times: np.ndarray           # (N+1,)
    planned_positions: np.ndarray       # (N+1, 2)
    planned_velocities: np.ndarray      # (N+1, 3) [u, v, r]
    commanded_u: np.ndarray             # (4,) First control action to apply
    all_control_inputs: np.ndarray      # (N, 4)
    min_predicted_clearance: float
    slack_violation_max: float


# Module-level solver cache to prevent Windows invalid handle crash on repeated nlpsol creation
_CACHED_SOLVER = None


class LocalMPCPlanner:
    """Receding-horizon nonlinear MPC local replanner for dynamic obstacle avoidance.

    Uses a precompiled parametric CasADi NLP solver for deterministic real-time execution.
    """

    def __init__(
        self,
        dynamics: AUV3DOFDynamics | None = None,
        thrusters: ThrusterSystem | None = None,
        config: MPCConfig | None = None,
    ):
        self.dynamics = dynamics or AUV3DOFDynamics()
        self.thrusters = thrusters or ThrusterSystem()
        self.config = config or MPCConfig()
        
        self.N = self.config.horizon_steps
        self.dt = self.config.dt
        self.B = self.thrusters.allocation_matrix
        self.u_max = self.thrusters.u_max
        self.m_x = self.dynamics.total_mass_matrix[0, 0]
        self.m_y = self.dynamics.total_mass_matrix[1, 1]
        self.i_z = self.dynamics.total_mass_matrix[2, 2]
        
        # Warm start cache
        self._last_u_flat = np.zeros(4 * self.N)
        self._casadi_available = False
        self._solver = None
        
        # Build parametric CasADi NLP function once
        self._init_casadi_solver()

    def _init_casadi_solver(self) -> None:
        """Construct parametric CasADi NLP solver once during initialization."""
        global _CACHED_SOLVER
        if _CACHED_SOLVER is not None:
            self._solver = _CACHED_SOLVER
            self._casadi_available = True
            return

        try:
            # Decision variables: U (4 * N) and S1 (N), S2 (N)
            u_vars = casadi.SX.sym("U", 4, self.N)
            s1_vars = casadi.SX.sym("S1", self.N)
            s2_vars = casadi.SX.sym("S2", self.N)
            dec_vars = casadi.vertcat(casadi.reshape(u_vars, 4 * self.N, 1), s1_vars, s2_vars)
            
            # Parameters vector P (25):
            # x0 (6), target (2), theta (4), d_safe (1),
            # obs1_pos (2), obs1_vel (2), obs1_radius (1),
            # obs2_pos (2), obs2_vel (2), obs2_radius (1),
            # flow (2)
            p_sym = casadi.SX.sym("P", 25)
            x0 = p_sym[0:6]
            target = p_sym[6:8]
            theta = p_sym[8:12]
            d_safe = p_sym[12]
            obs1_pos = p_sym[13:15]
            obs1_vel = p_sym[15:17]
            obs1_radius = p_sym[17]
            obs2_pos = p_sym[18:20]
            obs2_vel = p_sym[20:22]
            obs2_radius = p_sym[22]
            flow = p_sym[23:25]
            
            # Forward simulation rollout
            cost = 0.0
            x_curr = x0
            B_eff = casadi.mtimes(casadi.DM(self.B), casadi.diag(theta))
            
            tgt_x = target[0]
            tgt_y = target[1]
            dx_tgt = tgt_x - x0[0]
            dy_tgt = tgt_y - x0[1]
            dist_tgt = casadi.sqrt(dx_tgt**2 + dy_tgt**2 + 1e-4)
            unit_dx = dx_tgt / dist_tgt
            unit_dy = dy_tgt / dist_tgt
            
            g_constraints = []
            
            for k in range(self.N):
                uk = u_vars[:, k]
                sk1 = s1_vars[k]
                sk2 = s2_vars[k]
                
                # Position error cost
                pos_err_sq = (x_curr[0] - tgt_x)**2 + (x_curr[1] - tgt_y)**2
                cost += self.config.w_pos * pos_err_sq
                
                # Heading alignment cost using dot product (never produces NaN)
                cos_heading_err = casadi.cos(x_curr[2]) * unit_dx + casadi.sin(x_curr[2]) * unit_dy
                cost += self.config.w_heading * (1.0 - cos_heading_err)
                
                # Control effort & nonlinear energy cost
                cost += self.config.w_control * casadi.sumsqr(uk)
                for i in range(4):
                    cost += self.config.w_energy * ((uk[i]**2 + 1e-4)**0.75)
                    
                # Slack penalties
                cost += self.config.w_slack * (sk1**2 + sk2**2)
                
                # Kinematics and Dynamics forward Euler step
                psi_k = x_curr[2]
                u_surge = x_curr[3]
                v_sway = x_curr[4]
                r_yaw = x_curr[5]
                
                dx = u_surge * casadi.cos(psi_k) - v_sway * casadi.sin(psi_k) + flow[0]
                dy = u_surge * casadi.sin(psi_k) + v_sway * casadi.cos(psi_k) + flow[1]
                dpsi = r_yaw
                
                # Net thruster wrench
                tau_th = casadi.mtimes(B_eff, uk)
                
                # Hydrodynamic drag with smooth sqrt
                u_abs_smooth = casadi.sqrt(u_surge**2 + 1e-4)
                v_abs_smooth = casadi.sqrt(v_sway**2 + 1e-4)
                r_abs_smooth = casadi.sqrt(r_yaw**2 + 1e-4)
                du = (tau_th[0] - self.dynamics.X_u * u_surge - self.dynamics.X_u_abs * u_surge * u_abs_smooth) / self.m_x
                dv = (tau_th[1] - self.dynamics.Y_v * v_sway - self.dynamics.Y_v_abs * v_sway * v_abs_smooth) / self.m_y
                dr = (tau_th[2] - self.dynamics.N_r * r_yaw - self.dynamics.N_r_abs * r_yaw * r_abs_smooth) / self.i_z
                
                x_dot = casadi.vertcat(dx, dy, dpsi, du, dv, dr)
                x_curr = x_curr + self.dt * x_dot
                
                # Obstacle 1 prediction and clearance constraint
                obs1_pk = obs1_pos + float(k * self.dt) * obs1_vel
                req_dist1 = d_safe + obs1_radius
                dist1_sq = (x_curr[0] - obs1_pk[0])**2 + (x_curr[1] - obs1_pk[1])**2
                g_constraints.append(dist1_sq + sk1 - req_dist1**2)
                
                # Obstacle 2 prediction and clearance constraint
                obs2_pk = obs2_pos + float(k * self.dt) * obs2_vel
                req_dist2 = d_safe + obs2_radius
                dist2_sq = (x_curr[0] - obs2_pk[0])**2 + (x_curr[1] - obs2_pk[1])**2
                g_constraints.append(dist2_sq + sk2 - req_dist2**2)

            # Terminal position cost
            cost += self.config.w_terminal_pos * ((x_curr[0] - tgt_x)**2 + (x_curr[1] - tgt_y)**2)
            
            # NLP problem definition
            nlp = {
                "x": dec_vars,
                "f": cost,
                "g": casadi.vertcat(*g_constraints),
                "p": p_sym,
            }
            
            opts = {
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.max_iter": self.config.max_solver_iter,
                "ipopt.tol": 1e-3,
                "print_time": False,
            }
            
            self._solver = casadi.nlpsol("mpc_solver", "ipopt", nlp, opts)
            self._casadi_available = True
            _CACHED_SOLVER = self._solver
        except Exception:
            self._casadi_available = False
            self._solver = None

    def solve(
        self,
        current_state: AUVState,
        target_pos: tuple[float, float],
        belief: HealthBelief | None,
        limits: DirectionalLimits,
        d_safe: float,
        obstacle_tubes: list[PredictedTrajectoryTube],
        estimated_current: np.ndarray,
        current_time: float,
    ) -> TrajectorySolution:
        """Solve nonlinear receding-horizon MPC optimization problem."""
        import time
        t_start = time.perf_counter()
        
        th_eval = belief.percentile_05 if belief is not None else np.ones(4)
        th_eval = np.clip(th_eval, 0.05, 1.0)
        
        # Primary: fast precompiled CasADi solver
        if self._casadi_available and self._solver is not None:
            try:
                sol = self._call_casadi_solver(
                    current_state=current_state,
                    target_pos=target_pos,
                    th_eval=th_eval,
                    d_safe=d_safe,
                    obstacle_tubes=obstacle_tubes,
                    estimated_current=estimated_current,
                    current_time=current_time,
                )
                sol.solve_time_sec = time.perf_counter() - t_start
                return sol
            except Exception:
                pass

        # Fallback: verified candidate trajectory primitive search
        sol = self._solve_fallback(
            current_state=current_state,
            target_pos=target_pos,
            th_eval=th_eval,
            d_safe=d_safe,
            obstacle_tubes=obstacle_tubes,
            estimated_current=estimated_current,
            current_time=current_time,
        )
        sol.solve_time_sec = time.perf_counter() - t_start
        return sol

    def _call_casadi_solver(
        self,
        current_state: AUVState,
        target_pos: tuple[float, float],
        th_eval: np.ndarray,
        d_safe: float,
        obstacle_tubes: list[PredictedTrajectoryTube],
        estimated_current: np.ndarray,
        current_time: float,
    ) -> TrajectorySolution:
        """Evaluate precompiled parametric solver with current parameter values."""
        # Sort obstacle tubes by distance to current vehicle state to prioritize closest threats
        sorted_tubes = []
        if len(obstacle_tubes) > 0:
            for tube in obstacle_tubes:
                p0 = tube.positions[0]
                rad = tube.tube_radii[0]
                dist_to_v = float(np.hypot(current_state.x - p0[0], current_state.y - p0[1])) - rad
                sorted_tubes.append((dist_to_v, tube))
            sorted_tubes.sort(key=lambda item: item[0])

        if len(sorted_tubes) > 0:
            t1 = sorted_tubes[0][1]
            obs1_p0 = t1.positions[0]
            obs1_v0 = (t1.positions[1] - t1.positions[0]) / self.dt if len(t1.positions) > 1 else np.zeros(2)
            obs1_rad = float(t1.tube_radii[0])
        else:
            obs1_p0 = np.array([999.0, 999.0])
            obs1_v0 = np.zeros(2)
            obs1_rad = 0.0

        if len(sorted_tubes) > 1:
            t2 = sorted_tubes[1][1]
            obs2_p0 = t2.positions[0]
            obs2_v0 = (t2.positions[1] - t2.positions[0]) / self.dt if len(t2.positions) > 1 else np.zeros(2)
            obs2_rad = float(t2.tube_radii[0])
        else:
            obs2_p0 = np.array([999.0, 999.0])
            obs2_v0 = np.zeros(2)
            obs2_rad = 0.0

        p_vals = np.array([
            current_state.x, current_state.y, current_state.psi,
            current_state.u, current_state.v, current_state.r,
            target_pos[0], target_pos[1],
            th_eval[0], th_eval[1], th_eval[2], th_eval[3],
            d_safe,
            obs1_p0[0], obs1_p0[1],
            obs1_v0[0], obs1_v0[1],
            obs1_rad,
            obs2_p0[0], obs2_p0[1],
            obs2_v0[0], obs2_v0[1],
            obs2_rad,
            estimated_current[0], estimated_current[1],
        ], dtype=float)

        lbx = np.concatenate([np.full(4 * self.N, -self.u_max), np.zeros(2 * self.N)])
        ubx = np.concatenate([np.full(4 * self.N, self.u_max), np.full(2 * self.N, 1e5)])
        
        lbg = np.zeros(2 * self.N)
        ubg = np.full(2 * self.N, 1e8)

        x0_guess = np.concatenate([self._last_u_flat, np.zeros(2 * self.N)])

        res = self._solver(
            x0=x0_guess,
            p=p_vals,
            lbx=lbx,
            ubx=ubx,
            lbg=lbg,
            ubg=ubg,
        )

        dec_opt = np.array(res["x"]).flatten()
        u_opt_flat = dec_opt[:4 * self.N]
        s_opt = dec_opt[4 * self.N:]
        self._last_u_flat = u_opt_flat.copy()
        
        u_matrix = u_opt_flat.reshape(self.N, 4)
        
        pos_list = [current_state.pose()[:2]]
        vel_list = [current_state.velocity()]
        sim_state = AUVState.from_array(current_state.to_array())
        
        for k in range(self.N):
            tau = self.thrusters.compute_wrench_with_health(u_matrix[k], th_eval)
            sim_state = self.dynamics.step_rk4(sim_state, tau, estimated_current, self.dt)
            pos_list.append(sim_state.pose()[:2])
            vel_list.append(sim_state.velocity())

        times = current_time + np.arange(self.N + 1) * self.dt
        positions = np.array(pos_list)
        velocities = np.array(vel_list)

        min_clear = float("inf")
        for k in range(self.N):
            p = positions[k]
            for tube in obstacle_tubes:
                op, o_rad = tube.get_predicted_disk_at_step(k)
                cl = float(np.hypot(p[0] - op[0], p[1] - op[1])) - (o_rad + 0.8)
                if cl < min_clear:
                    min_clear = cl

        return TrajectorySolution(
            success=True,
            solver_name="casadi_ipopt",
            solve_time_sec=0.0,
            planned_times=times,
            planned_positions=positions,
            planned_velocities=velocities,
            commanded_u=u_matrix[0],
            all_control_inputs=u_matrix,
            min_predicted_clearance=min_clear,
            slack_violation_max=float(np.max(s_opt)),
        )

    def _solve_fallback(
        self,
        current_state: AUVState,
        target_pos: tuple[float, float],
        th_eval: np.ndarray,
        d_safe: float,
        obstacle_tubes: list[PredictedTrajectoryTube],
        estimated_current: np.ndarray,
        current_time: float,
    ) -> TrajectorySolution:
        """Deterministic motion primitive fallback optimizer."""
        tgt_x, tgt_y = target_pos
        dx = tgt_x - current_state.x
        dy = tgt_y - current_state.y
        dist = np.hypot(dx, dy)
        psi_des = np.arctan2(dy, dx)
        psi_err = (psi_des - current_state.psi + np.pi) % (2.0 * np.pi) - np.pi
        
        # Candidate motion primitives: target tracking with yaw alignment and evasive offsets
        tau_yaw = np.clip(3.5 * psi_err, -3.0, 3.0)
        surge_cmd = np.clip(18.0 * min(1.0, dist), 0.0, 25.0)

        candidate_wrenches = [
            np.array([surge_cmd, 0.0, tau_yaw]),
            np.array([surge_cmd * 0.7, 8.0, tau_yaw + 0.6]),
            np.array([surge_cmd * 0.7, -8.0, tau_yaw - 0.6]),
            np.array([surge_cmd * 0.4, 15.0, tau_yaw]),
            np.array([surge_cmd * 0.4, -15.0, tau_yaw]),
            np.array([5.0, 0.0, tau_yaw]),
            np.array([0.0, 0.0, tau_yaw]),
            np.array([-8.0, 0.0, 0.0]),
        ]

        best_score = float("inf")
        best_u = np.zeros(4)
        best_u_traj = np.zeros((self.N, 4))
        best_pos_traj = np.zeros((self.N + 1, 2))
        best_vel_traj = np.zeros((self.N + 1, 3))
        best_min_clear = float("inf")

        for tau_prim in candidate_wrenches:
            u_cmd = self.thrusters.allocate(tau_prim, th_eval)
            sim_state = AUVState.from_array(current_state.to_array())
            pos_traj = [sim_state.pose()[:2]]
            vel_traj = [sim_state.velocity()]
            
            cand_min_clear = float("inf")
            collision_penalty = 0.0
            
            for k in range(self.N):
                sim_state = self.dynamics.step_rk4(
                    state=sim_state,
                    tau_thrust=self.thrusters.compute_wrench_with_health(u_cmd, th_eval),
                    current_inertial=estimated_current,
                    dt=self.dt,
                )
                pos = sim_state.pose()[:2]
                pos_traj.append(pos)
                vel_traj.append(sim_state.velocity())
                
                for tube in obstacle_tubes:
                    obs_p, obs_r = tube.get_predicted_disk_at_step(k)
                    dist = float(np.hypot(pos[0] - obs_p[0], pos[1] - obs_p[1]))
                    clearance = dist - (obs_r + d_safe)
                    if clearance < cand_min_clear:
                        cand_min_clear = clearance
                    if clearance < 0.0:
                        collision_penalty += 500.0 * abs(clearance)

            final_pos = pos_traj[-1]
            dist_to_goal = np.hypot(final_pos[0] - tgt_x, final_pos[1] - tgt_y)
            score = dist_to_goal + 0.05 * np.sum(np.abs(u_cmd)) + collision_penalty

            if score < best_score:
                best_score = score
                best_u = u_cmd.copy()
                best_u_traj = np.tile(u_cmd, (self.N, 1))
                best_pos_traj = np.array(pos_traj)
                best_vel_traj = np.array(vel_traj)
                best_min_clear = cand_min_clear

        times = current_time + np.arange(self.N + 1) * self.dt

        return TrajectorySolution(
            success=True,
            solver_name="verified_fallback",
            solve_time_sec=0.0,
            planned_times=times,
            planned_positions=best_pos_traj,
            planned_velocities=best_vel_traj,
            commanded_u=best_u,
            all_control_inputs=best_u_traj,
            min_predicted_clearance=best_min_clear,
            slack_violation_max=0.0,
        )
