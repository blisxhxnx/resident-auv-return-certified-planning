"""Master resident AUV planner integrating estimation, capability, certification, and MPC."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from resident_auv.capability.envelope import CapabilityEnvelope, DirectionalLimits
from resident_auv.health.disturbance_estimator import DisturbanceEstimator
from resident_auv.health.particle_filter import HealthParticleFilter, HealthBelief
from resident_auv.perception.prediction import ObstaclePredictor, PredictedTrajectoryTube
from resident_auv.perception.tracker import ObstacleKalmanTracker
from resident_auv.planning.certificate import ReturnFeasibilityCertificate, ReturnCertificateResult
from resident_auv.planning.d_safe import AdaptiveSafetyDistance
from resident_auv.planning.mode_manager import ModeManager, PlannerMode
from resident_auv.planning.mpc import LocalMPCPlanner, TrajectorySolution
from resident_auv.planning.probing import ActiveProbingManager
from resident_auv.sim.dynamics import AUVState
from resident_auv.sim.obstacles import StaticStructure
from resident_auv.sim.sensors import SensorObservations


@dataclass
class PlannerConfig:
    """Master planner operational settings."""
    replan_interval_sec: float = 0.5     # Fixed replanning cycle (2 Hz)
    dock_capture_radius: float = 1.2     # Distance to consider docked (m)
    waypoint_capture_radius: float = 2.0 # Distance to switch to next inspection waypoint (m)
    
    # Event-triggered replanning thresholds
    health_shift_trigger: float = 0.15   # Trigger replan if belief shifts by more than this
    current_shift_trigger: float = 0.15  # Trigger replan if current estimate shifts by more than this (m/s)
    
    # Feature flags for ablation studies
    enable_adaptive_margin: bool = True  # If False, uses fixed baseline safety margin
    enable_return_certificate: bool = True # If False, executes without return gating
    enable_active_probing: bool = True   # If False, diagnostic probing is disabled
    enable_health_aware_mpc: bool = True # If False, MPC assumes healthy actuators


@dataclass
class PlannerStepOutput:
    """Full telemetry and plan generated at each planning cycle."""
    timestamp: float
    current_mode: PlannerMode
    commanded_u: np.ndarray              # First control action to execute
    current_d_safe: float
    health_belief: HealthBelief
    limits: DirectionalLimits
    certificate_result: ReturnCertificateResult
    planned_trajectory: TrajectorySolution | None
    current_target_waypoint: tuple[float, float]
    all_obstacle_tubes: list[PredictedTrajectoryTube]
    is_event_replan: bool
    replan_reason: str


class ResidentAUVPlanner:
    """Health-belief-conditioned, return-certified adaptive local replanner."""

    def __init__(
        self,
        config: PlannerConfig | None = None,
        dock_pos: tuple[float, float] = (0.0, 0.0),
        waypoints: list[tuple[float, float]] | None = None,
        static_structures: list[StaticStructure] | None = None,
    ):
        self.config = config or PlannerConfig()
        self.dock_pos = dock_pos
        self.waypoints = waypoints or [(15.0, 5.0), (30.0, 10.0), (45.0, 8.0)]
        self.current_wp_idx = 0
        self.static_structures = static_structures or []

        # Internal sub-modules
        self.tracker = ObstacleKalmanTracker()
        self.predictor = ObstaclePredictor()
        self.health_pf = HealthParticleFilter()
        self.dist_est = DisturbanceEstimator()
        self.capability = CapabilityEnvelope()
        self.safety_calc = AdaptiveSafetyDistance()
        self.certificate = ReturnFeasibilityCertificate()
        self.mode_mgr = ModeManager()
        self.probing_mgr = ActiveProbingManager()
        self.mpc = LocalMPCPlanner()

        # State tracking
        self.last_replan_time = -1.0
        self.last_belief_mean = np.ones(4)
        self.last_current_est = np.zeros(2)
        self.last_cert_valid = True
        self.last_cert_result: ReturnCertificateResult | None = None
        self.last_cert_time = -1.0
        self.last_cert_pos: tuple[float, float] | None = None
        self.last_solution: TrajectorySolution | None = None
        self.mission_completed = False

        # Optional global-route hook (live graph navigation). Signature:
        #   fn(position, default_target, mode, returning_to_dock) -> target (x, y)
        # When None (default, used by all benchmark runs) behaviour is unchanged.
        self.route_target_fn = None

    def step(
        self,
        observations: SensorObservations,
        remaining_energy_j: float,
        reserve_energy_j: float,
        dt: float,
    ) -> PlannerStepOutput:
        """Process sensor readings and generate optimal control input."""
        current_time = observations.timestamp
        meas_pose = observations.measured_pose
        meas_vel = observations.measured_vel
        meas_accel = observations.measured_accel
        pos_2d = (meas_pose[0], meas_pose[1])
        psi = meas_pose[2]

        # 1. Update dynamic obstacle tracker
        tracked_obs = self.tracker.update(
            detections=observations.obstacle_detections,
            current_time=current_time,
            dt=dt,
        )

        # 2. Predict future obstacle trajectory tubes
        dynamic_obstacle_tubes = self.predictor.predict_all(
            obstacles=tracked_obs,
            horizon_steps=self.config.replan_interval_sec and 10,
            dt=0.5,
            start_time=current_time,
        )
        static_tubes = []
        for st in self.static_structures:
            if getattr(st, "structure_type", "") == "dock":
                continue
            sx = float(getattr(st, "x", 0.0))
            sy = float(getattr(st, "y", 0.0))
            srad = float(getattr(st, "radius", 1.0))
            n_steps = 10
            static_tubes.append(PredictedTrajectoryTube(
                obstacle_id=getattr(st, "structure_type", "static"),
                radius_base=srad,
                timestamps=current_time + np.arange(n_steps) * 0.5,
                positions=np.tile(np.array([sx, sy]), (n_steps, 1)),
                tube_radii=np.full(n_steps, srad),
            ))
        all_obstacle_tubes = dynamic_obstacle_tubes + static_tubes

        # 3. Update health particle filter and disturbance estimator
        cur_est_current = self.dist_est.current_estimate
        belief = self.health_pf.update(observations, cur_est_current, dt)

        # Predict acceleration for disturbance residual using belief thrust and full hydrodynamics
        tau_thrust_pred = self.capability.thrusters.compute_wrench_with_health(observations.commanded_u, belief.mean)
        pred_accel = self.capability.dynamics.acceleration(
            nu=meas_vel,
            psi=psi,
            tau_thrust=tau_thrust_pred,
            current_inertial=cur_est_current,
        )
        self.dist_est.update(meas_vel, meas_accel, pred_accel, psi, dt)
        cur_est_current = self.dist_est.current_estimate

        # 4. Capability envelope
        if self.config.enable_health_aware_mpc:
            _, limits, _ = self.capability.compute_envelope(belief=belief)
        else:
            _, limits, _ = self.capability.compute_envelope(deterministic_theta=np.ones(4))

        # 5. Dynamic obstacle safety margin (adaptive vs baseline fixed)
        min_obs_dist = float("inf")
        for trk in tracked_obs:
            d = float(np.hypot(pos_2d[0] - trk.position[0], pos_2d[1] - trk.position[1]))
            if d < min_obs_dist:
                min_obs_dist = d

        if self.config.enable_adaptive_margin:
            d_safe = self.safety_calc.compute_d_safe(
                limits=limits,
                v_rel=max(0.4, float(np.linalg.norm(meas_vel[:2]))),
                belief=belief,
            )
        else:
            d_safe = self.safety_calc.compute_fixed_baseline_margin()

        # 6. Waypoint progress check
        target_pos = self._get_target_waypoint(pos_2d)

        # 7. Check return-feasibility certificate
        if self.config.enable_return_certificate:
            dist_moved = float(np.hypot(pos_2d[0] - self.last_cert_pos[0], pos_2d[1] - self.last_cert_pos[1])) if self.last_cert_pos is not None else 999.0
            need_cert_check = (
                self.last_cert_result is None
                or (current_time - self.last_cert_time >= 0.45)
                or (dist_moved > 0.4)
            )
            if need_cert_check:
                cert_result = self.certificate.check_certificate(
                    terminal_pos=pos_2d,
                    terminal_time=current_time,
                    dock_pos=self.dock_pos,
                    remaining_energy_j=remaining_energy_j,
                    reserve_energy_j=reserve_energy_j,
                    belief=belief if self.config.enable_health_aware_mpc else None,
                    limits=limits,
                    obstacle_tubes=dynamic_obstacle_tubes,
                    static_structures=self.static_structures,
                    estimated_current=cur_est_current,
                )
                self.last_cert_result = cert_result
                self.last_cert_time = current_time
                self.last_cert_pos = pos_2d
            else:
                cert_result = self.last_cert_result
        else:
            # Baseline: dummy valid certificate without safety gate
            cert_result = ReturnCertificateResult(
                is_valid=True,
                reason="certificate_disabled_baseline",
                return_path=[pos_2d, self.dock_pos],
                energy_margin_joules=remaining_energy_j - reserve_energy_j,
            )

        # 8. Check active health probing
        is_probing = False
        delta_u_probe = np.zeros(4)
        if self.config.enable_active_probing:
            is_probing, delta_u_probe = self.probing_mgr.step(
                dt=dt,
                belief=belief,
                cert_result=cert_result,
                min_obstacle_distance=min_obs_dist,
            )

        # 9. Evaluate Mode transitions
        severe_fault = float(np.min(belief.mean)) < 0.35
        current_mode = self.mode_mgr.evaluate_mode(
            current_time=current_time,
            dt=dt,
            min_obstacle_dist=min_obs_dist,
            cert_result=cert_result,
            belief=belief,
            is_probing=is_probing,
            mission_completed=self.mission_completed,
            severe_fault_detected=severe_fault,
        )

        # Determine target position conditioned on active operational mode
        if current_mode == PlannerMode.HOLD:
            target_pos = pos_2d
        elif current_mode in (PlannerMode.RETURN, PlannerMode.DETOUR) or self.mode_mgr.returning_to_dock:
            target_pos = self._get_return_waypoint(pos_2d, cert_result.return_path)
        else:
            target_pos = self._get_target_waypoint(pos_2d)

        # Optional: steer along a global graph route (A*/LPA*) towards the mode's goal
        if self.route_target_fn is not None and current_mode != PlannerMode.HOLD:
            returning = bool(
                self.mode_mgr.returning_to_dock
                or current_mode in (PlannerMode.RETURN, PlannerMode.DETOUR)
            )
            target_pos = tuple(self.route_target_fn(pos_2d, target_pos, current_mode, returning))

        # 10. Check if replanning is triggered (fixed cycle or event trigger)
        should_replan, is_event, reason = self._check_replanning_triggers(
            current_time=current_time,
            belief_mean=belief.mean,
            current_est=cur_est_current,
            tracked_obstacles=tracked_obs,
            cert_result=cert_result,
        )

        # 11. Run MPC if triggered
        if should_replan or self.last_solution is None:
            auv_state = AUVState.from_array(
                np.array([pos_2d[0], pos_2d[1], psi, meas_vel[0], meas_vel[1], meas_vel[2]]),
                meas_accel,
            )
            sol = self.mpc.solve(
                current_state=auv_state,
                target_pos=target_pos,
                belief=belief if self.config.enable_health_aware_mpc else None,
                limits=limits,
                d_safe=d_safe,
                obstacle_tubes=all_obstacle_tubes,
                estimated_current=cur_est_current,
                current_time=current_time,
            )
            self.last_solution = sol
            self.last_replan_time = current_time
            self.last_belief_mean = belief.mean.copy()
            self.last_current_est = cur_est_current.copy()

        # Command first action, augmented with active probing dither if active
        cmd_u = self.last_solution.commanded_u.copy()
        if is_probing:
            cmd_u += delta_u_probe
        cmd_u = np.clip(cmd_u, -self.capability.u_max, self.capability.u_max)

        return PlannerStepOutput(
            timestamp=current_time,
            current_mode=current_mode,
            commanded_u=cmd_u,
            current_d_safe=d_safe,
            health_belief=belief,
            limits=limits,
            certificate_result=cert_result,
            planned_trajectory=self.last_solution,
            current_target_waypoint=target_pos,
            all_obstacle_tubes=all_obstacle_tubes,
            is_event_replan=is_event,
            replan_reason=reason,
        )

    def _get_return_waypoint(
        self,
        current_pos: tuple[float, float],
        cert_path: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Track collision-free certified path back to docking station."""
        if not cert_path or len(cert_path) < 2:
            return self.dock_pos
            
        for pt in cert_path[1:]:
            d = np.hypot(current_pos[0] - pt[0], current_pos[1] - pt[1])
            if d > self.config.waypoint_capture_radius:
                return pt
        return self.dock_pos

    def _get_target_waypoint(self, current_pos: tuple[float, float]) -> tuple[float, float]:
        """Advance waypoint sequence upon reaching threshold distance."""
        if self.current_wp_idx >= len(self.waypoints):
            self.mission_completed = True
            return self.dock_pos

        target = self.waypoints[self.current_wp_idx]
        dist_to_wp = np.hypot(current_pos[0] - target[0], current_pos[1] - target[1])
        if dist_to_wp < self.config.waypoint_capture_radius:
            self.current_wp_idx += 1
            if self.current_wp_idx >= len(self.waypoints):
                self.mission_completed = True
                return self.dock_pos
            return self.waypoints[self.current_wp_idx]

        return target

    def _check_replanning_triggers(
        self,
        current_time: float,
        belief_mean: np.ndarray,
        current_est: np.ndarray,
        tracked_obstacles: list,
        cert_result: ReturnCertificateResult,
    ) -> tuple[bool, bool, str]:
        """Evaluate both fixed-cycle replanning and event-triggered replanning conditions."""
        # 1. Event triggers
        belief_shift = float(np.max(np.abs(belief_mean - self.last_belief_mean)))
        if belief_shift > self.config.health_shift_trigger:
            return True, True, f"Actuator belief shift ({belief_shift:.2f}) exceeded threshold"

        current_shift = float(np.linalg.norm(current_est - self.last_current_est))
        if current_shift > self.config.current_shift_trigger:
            return True, True, f"Ocean current shift ({current_shift:.2f} m/s) exceeded threshold"

        if not cert_result.is_valid and self.last_cert_valid:
            self.last_cert_valid = False
            return True, True, f"Return certificate status changed to INVALID ({cert_result.reason})"
        elif cert_result.is_valid:
            self.last_cert_valid = True

        # 2. Fixed cycle replanning
        time_since_last = current_time - self.last_replan_time
        if time_since_last >= self.config.replan_interval_sec:
            return True, False, "Fixed replanning cycle"

        return False, False, ""
