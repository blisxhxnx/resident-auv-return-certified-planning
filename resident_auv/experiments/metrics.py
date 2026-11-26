"""Evaluation metrics computation and aggregate statistical reporting."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ExperimentMetrics:
    """Comprehensive performance metrics for an executed simulation run."""
    scenario_name: str
    method_name: str
    seed: int
    total_time_sec: float
    
    # Safety metrics
    collision_occurred: bool
    collision_count: int
    near_miss_count: int                # Timesteps with clearance < 0.4 m
    min_clearance_m: float
    
    # Mission and return metrics
    dock_return_success: bool
    mission_completion_fraction: float  # [0.0, 1.0]
    waypoints_completed: int
    total_waypoints: int
    
    # Energy metrics
    total_energy_used_wh: float
    final_soc: float
    energy_margin_at_dock_wh: float     # (Remaining - Reserve) at docking
    
    # Diagnostic and estimation metrics
    time_to_detect_fault_sec: float     # Delay from fault onset to estimate < 0.75
    thruster_health_rmse: float         # RMSE between true and estimated health
    final_health_entropy: float
    
    # Solver & replanning metrics
    mean_replan_latency_ms: float
    max_replan_latency_ms: float
    certificate_rejections: int
    
    # Time spent in operating modes
    time_in_mission_sec: float = 0.0
    time_in_avoid_sec: float = 0.0
    time_in_probe_sec: float = 0.0
    time_in_hold_sec: float = 0.0
    time_in_detour_sec: float = 0.0
    time_in_return_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario_name,
            "method": self.method_name,
            "seed": self.seed,
            "dock_success": int(self.dock_return_success),
            "collision": int(self.collision_occurred),
            "min_clearance_m": round(self.min_clearance_m, 3),
            "near_misses": self.near_miss_count,
            "mission_fraction": round(self.mission_completion_fraction, 2),
            "energy_used_wh": round(self.total_energy_used_wh, 2),
            "margin_dock_wh": round(self.energy_margin_at_dock_wh, 2),
            "detection_delay_s": round(self.time_to_detect_fault_sec, 2),
            "health_rmse": round(self.thruster_health_rmse, 4),
            "mean_latency_ms": round(self.mean_replan_latency_ms, 2),
            "cert_rejections": self.certificate_rejections,
            "t_mission_s": round(self.time_in_mission_sec, 1),
            "t_avoid_s": round(self.time_in_avoid_sec, 1),
            "t_probe_s": round(self.time_in_probe_sec, 1),
            "t_hold_s": round(self.time_in_hold_sec, 1),
            "t_return_s": round(self.time_in_return_sec, 1),
        }


def compute_metrics_from_log(log: any) -> ExperimentMetrics:
    """Extract quantitative performance metrics from a SimulationLog instance."""
    times = np.array(log.times)
    dt = times[1] - times[0] if len(times) > 1 else 0.1
    
    # Clearances
    clearances = np.array(log.min_clearances)
    min_clear = float(np.min(clearances)) if len(clearances) > 0 else 999.0
    near_misses = int(np.sum(clearances < 0.40))
    col_occurred = bool(min_clear <= 0.0 or log.world_collision_flag)
    
    # Docking check: distance to dock at final time
    dock_x, dock_y = log.config.dock_x, log.config.dock_y
    final_x, final_y = log.auv_x[-1], log.auv_y[-1]
    dist_to_dock = float(np.hypot(final_x - dock_x, final_y - dock_y))
    
    # Docking success requires:
    # 1. The vehicle actively returned to the docking station (entered RETURN mode or completed mission)
    # 2. Position is strictly within the specified dock radius (no artificial slop)
    # 3. No collision occurred during the mission
    # 4. Battery has sufficient remaining energy
    was_returning = ("RETURN" in log.planner_modes) or (getattr(log, "waypoints_reached", 0) >= len(log.config.waypoints))
    dock_success = bool(
        dist_to_dock <= log.config.dock_radius
        and was_returning
        and not col_occurred
        and log.battery_soc[-1] > 0.05
    )
    
    # Energy
    energy_used_wh = float(log.energy_consumed[-1] / 3600.0)
    final_soc = float(log.battery_soc[-1])
    reserve_wh = float(log.reserve_energy[-1] / 3600.0)
    remaining_wh = float(log.remaining_energy[-1] / 3600.0)
    margin_dock_wh = remaining_wh - reserve_wh
    
    # Health estimation RMSE
    true_th = np.array(log.true_health)       # (T, 4)
    est_th = np.array(log.estimated_health)   # (T, 4)
    rmse = float(np.sqrt(np.mean((true_th - est_th)**2)))
    
    # Fault detection latency
    detection_delay = -1.0
    if log.config.fault_type != "none":
        f_idx = log.config.fault_thruster
        f_time = log.config.fault_time
        # Find first time t > f_time where est_th[t, f_idx] drops below 0.75
        post_fault_mask = (times >= f_time)
        if np.any(post_fault_mask):
            sub_times = times[post_fault_mask]
            sub_est = est_th[post_fault_mask, f_idx]
            detected_indices = np.where(sub_est < 0.75)[0]
            if len(detected_indices) > 0:
                detection_delay = float(sub_times[detected_indices[0]] - f_time)

    # Rejection count and latency
    cert_rejections = int(np.sum([not v for v in log.cert_valid]))
    latencies_ms = np.array(log.solver_latencies) * 1000.0
    mean_lat = float(np.mean(latencies_ms)) if len(latencies_ms) > 0 else 0.0
    max_lat = float(np.max(latencies_ms)) if len(latencies_ms) > 0 else 0.0

    # Mode durations
    modes = log.planner_modes
    time_mission = float(np.sum([m == "MISSION" for m in modes]) * dt)
    time_avoid = float(np.sum([m == "AVOID" for m in modes]) * dt)
    time_probe = float(np.sum([m == "PROBE" for m in modes]) * dt)
    time_hold = float(np.sum([m == "HOLD" for m in modes]) * dt)
    time_detour = float(np.sum([m == "DETOUR" for m in modes]) * dt)
    time_return = float(np.sum([m == "RETURN" for m in modes]) * dt)

    wps_completed = getattr(log, "waypoints_reached", 0)
    total_wps = len(log.config.waypoints)
    frac_completed = float(wps_completed / max(1, total_wps))

    return ExperimentMetrics(
        scenario_name=log.scenario_name,
        method_name=log.method_name,
        seed=log.config.seed,
        total_time_sec=float(times[-1] if len(times) > 0 else 0.0),
        collision_occurred=col_occurred,
        collision_count=1 if col_occurred else 0,
        near_miss_count=near_misses,
        min_clearance_m=min_clear,
        dock_return_success=dock_success,
        mission_completion_fraction=frac_completed,
        waypoints_completed=wps_completed,
        total_waypoints=total_wps,
        total_energy_used_wh=energy_used_wh,
        final_soc=final_soc,
        energy_margin_at_dock_wh=margin_dock_wh,
        time_to_detect_fault_sec=max(0.0, detection_delay),
        thruster_health_rmse=rmse,
        final_health_entropy=float(log.belief_entropy[-1]) if len(log.belief_entropy) > 0 else 0.0,
        mean_replan_latency_ms=mean_lat,
        max_replan_latency_ms=max_lat,
        certificate_rejections=cert_rejections,
        time_in_mission_sec=time_mission,
        time_in_avoid_sec=time_avoid,
        time_in_probe_sec=time_probe,
        time_in_hold_sec=time_hold,
        time_in_detour_sec=time_detour,
        time_in_return_sec=time_return,
    )
