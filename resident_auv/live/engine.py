"""Interactive live mission engine.

Runs the *same* SubseaWorld + ResidentAUVPlanner used by the benchmark (S1-S5),
step by step, and adds:

* GraphNavigator: lattice graph, A* (initial leg plan) and LPA* (incremental
  replanning) that supplies the planner's target through ``route_target_fn``.
* Operator-placed obstacles (click-to-place): physical obstacles in the world
  (collision, sonar detection -> tracker -> MPC tubes / certificate) and, via the
  operator report, blocked vertices in the navigation graph.
* Live fault injection: actuator fault, battery degradation, sensor fault
  (simulator side only; the planner learns about them through its estimators).
* A bounded telemetry history for the engineering analytics plots.

Thread-safety: every public method takes ``self.lock``.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from resident_auv.experiments.baselines import get_planner_for_method
from resident_auv.experiments.run_scenario import ScenarioRunner
from resident_auv.live.graph_navigator import GraphNavigator, PlanRecord
from resident_auv.planning.mode_manager import PlannerMode
from resident_auv.sim.obstacles import DynamicObstacle

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENARIO_DIR = os.path.join(_ROOT, "resident_auv", "experiments", "scenarios")

SCENARIOS: Dict[str, Dict[str, str]] = {
    "s1": {"file": "s1_thruster_failure.yaml", "label": "S1 - Partial thruster loss, cross-current, crossing ROV"},
    "s2": {"file": "s2_ambiguous_fault.yaml", "label": "S2 - Ambiguous fault, nearby obstacle"},
    "s3": {"file": "s3_blocked_dock.yaml", "label": "S3 - Dock approach blocked, low battery"},
    "s4": {"file": "s4_progressive_fouling.yaml", "label": "S4 - Progressive actuator fouling"},
    "s5": {"file": "s5_multiple_obstacles.yaml", "label": "S5 - Multiple dynamic obstacles"},
}
METHODS = ["proposed", "b4_fixed_margin", "b6_no_certificate", "b2_unaware_energy", "conventional"]

THRUSTER_NAMES = ["T1 fore (+y side)", "T2 fore (-y side)", "T3 aft (+y side)", "T4 aft (-y side)"]
CELL_SIZE = 2.0
LOOKAHEAD_M = 4.0
DETECTION_THRESHOLD = 0.75      # Same criterion as experiments/metrics.py
HISTORY_MAX = 6000


def _f(x: Any, nd: int = 3) -> Optional[float]:
    """JSON-safe rounded float (None for inf / nan)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def default_live_settings() -> Dict[str, Dict[str, Any]]:
    return {
        "actuator": {"scheduled": True, "manual": False, "thruster": 2, "severity": 0.5, "profile": "abrupt"},
        "battery": {"enabled": False, "charge_loss": 0.30, "loss_multiplier": 1.6},
        "sensor": {"enabled": False, "type": "sonar", "severity": 0.7},
    }


@dataclass
class UserObstacle:
    id: str
    x: float
    y: float
    radius: float
    t_placed: float


class LiveMissionEngine:
    """Owns one live mission; stepped by a background thread or manually (tests)."""

    def __init__(self, scenario: str = "s1", method: str = "proposed", seed: int = 42,
                 env_overrides: Optional[Dict[str, float]] = None):
        self.lock = threading.RLock()
        self.version = 0
        self.speed = 1.0
        self.running = False
        self.live_settings = default_live_settings()
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self.realtime_factor = 0.0
        self.configure(scenario, method, seed, env_overrides)

    # ================================================================== setup
    def configure(self, scenario: str, method: str, seed: int,
                  env_overrides: Optional[Dict[str, float]] = None) -> None:
        with self.lock:
            scenario = scenario.lower()
            if scenario not in SCENARIOS:
                raise ValueError(f"Unknown scenario {scenario}")
            self.scenario = scenario
            self.method = method
            self.seed = int(seed)
            self.env_overrides = dict(env_overrides or {})
            self.reset()

    def reset(self) -> None:
        with self.lock:
            path = os.path.join(SCENARIO_DIR, SCENARIOS[self.scenario]["file"])
            raw, cfg = ScenarioRunner.load_scenario_yaml(path)
            cfg.seed = self.seed
            ov = self.env_overrides
            if "current_vx" in ov or "current_vy" in ov:
                cur = dict(raw.get("current", {}))
                cur["v_base_x"] = float(ov.get("current_vx", cur.get("v_base_x", 0.2)))
                cur["v_base_y"] = float(ov.get("current_vy", cur.get("v_base_y", 0.15)))
                raw["current"] = cur
            if "capacity_wh" in ov or "reserve_fraction" in ov:
                bat = dict(raw.get("battery", {}))
                bat["capacity_wh"] = float(ov.get("capacity_wh", bat.get("capacity_wh", 50.0)))
                bat["reserve_fraction"] = float(ov.get("reserve_fraction", bat.get("reserve_fraction", 0.2)))
                raw["battery"] = bat
            self.raw = raw
            self.cfg = cfg
            # Display label (YAML "name" is decoded with the platform codepage by the benchmark loader)
            self.scenario_name = SCENARIOS[self.scenario]["label"]
            self.scheduled_fault = {
                "type": cfg.fault_type, "time": cfg.fault_time, "thruster": cfg.fault_thruster,
                "severity": cfg.fault_severity, "fouling_rate": cfg.fouling_rate,
            }

            self.world = ScenarioRunner.build_world(raw, cfg)
            self.planner = get_planner_for_method(
                method=self.method, dock_pos=(cfg.dock_x, cfg.dock_y), waypoints=cfg.waypoints,
                static_structures=self.world.obstacles.static_structures,
            )
            self.planner.route_target_fn = self._route_target

            # ---- navigation graph over the scenario domain
            xs = [cfg.dock_x, cfg.init_x] + [w[0] for w in cfg.waypoints] + [s[0] for s in cfg.structures]
            ys = [cfg.dock_y, cfg.init_y] + [w[1] for w in cfg.waypoints] + [s[1] for s in cfg.structures]
            for o in raw.get("dynamic_obstacles", []):
                xs.append(float(o.get("x", 0.0)))
                ys.append(float(o.get("y", 0.0)))
            m = 6.0
            bounds = (
                math.floor((min(xs) - m) / CELL_SIZE) * CELL_SIZE,
                math.ceil((max(xs) + m) / CELL_SIZE) * CELL_SIZE,
                math.floor((min(ys) - m) / CELL_SIZE) * CELL_SIZE,
                math.ceil((max(ys) + m) / CELL_SIZE) * CELL_SIZE,
            )
            belief0 = self.planner.health_pf.current_belief
            limits0 = self._limits(belief0)
            clearance0 = self._graph_clearance(limits0, belief0)
            self.nav = GraphNavigator(bounds, CELL_SIZE, self.planner.certificate.energy_model, clearance0)
            for sx, sy, sr, st in cfg.structures:
                self.nav.add_map_obstacle(sx, sy, sr, st)
            self.nav.graph.update_obstacles()
            self.nav.set_cost_model(self._cost_theta(belief0), self.planner.dist_est.current_estimate,
                                    limits0.v_cruise_max)
            self.applied_clearance = clearance0
            self.applied_cost = (self._cost_theta(belief0), self.planner.dist_est.current_estimate.copy(),
                                 limits0.v_cruise_max)
            self.last_cost_update_t = -1e9
            self.last_clear_update_t = -1e9
            self.cost_updates = 0
            self._topology = self.nav.topology()

            # ---- runtime state
            self.u_cmd = np.zeros(self.world.thrusters.num_thrusters)
            self.last_obs = None
            self.last_out = None
            self.finished: Optional[str] = None
            self.collision_logged = False
            self.user_obstacles: Dict[str, UserObstacle] = {}
            self._next_obs_id = 1
            self.events: List[Dict[str, Any]] = []
            self.route_history: List[Dict[str, Any]] = []
            self.history: Dict[str, list] = {k: [] for k in (
                "t", "x", "y", "mx", "my", "speed", "mode", "remaining_wh", "reserve_wh", "return_wh",
                "margin_wh", "cert_valid", "clearance", "d_safe", "buffer", "graph_clearance",
                "cross_track", "nav_err", "mean", "p05", "p95", "true", "soc", "power_w")}
            self._mode_hist_len = 0
            self._fault_onset: Optional[float] = None
            self._fault_thruster: Optional[int] = None
            self._fault_detected = False
            self._degraded_flags = [False] * 4
            self.mission_energy = {"required_wh": None, "available_wh": None, "feasible": None, "t": -1e9}
            self.applied_live = {"actuator": None, "battery": None, "sensor": None}
            self.running = False
            self.version += 1
            self._event("info", f"Mission loaded: {self.scenario_name} | method={self.method} | seed={self.seed}")

            # Initial A* plan for the first leg (vehicle at its start pose)
            self._ensure_leg((cfg.init_x, cfg.init_y), returning=False)
            self._apply_live_settings_locked()

    # ================================================================== helpers
    def _limits(self, belief):
        if self.planner.config.enable_health_aware_mpc:
            _, limits, _ = self.planner.capability.compute_envelope(belief=belief)
        else:
            _, limits, _ = self.planner.capability.compute_envelope(deterministic_theta=np.ones(4))
        return limits

    def _cost_theta(self, belief) -> np.ndarray:
        if self.planner.config.enable_health_aware_mpc:
            return np.clip(belief.percentile_05, 0.05, 1.0).copy()
        return np.ones(4)

    def _graph_clearance(self, limits, belief) -> float:
        """Inflation radius around obstacles = d_safe without the obstacle-radius term."""
        sc = self.planner.safety_calc
        if self.planner.config.enable_adaptive_margin:
            c = sc.compute_d_safe(limits=limits, v_rel=limits.v_cruise_max, belief=belief, r_obstacle=0.0)
        else:
            c = sc.compute_fixed_baseline_margin(r_obstacle=0.0)
        return round(float(c), 2)

    def _event(self, kind: str, msg: str) -> None:
        t = float(self.world.current_time) if hasattr(self, "world") else 0.0
        self.events.append({"t": round(t, 1), "kind": kind, "msg": msg})
        if len(self.events) > 200:
            self.events = self.events[-200:]

    def _plan_event(self, rec: Optional[PlanRecord], label_extra: str = "") -> None:
        if rec is None:
            return
        cost_wh = rec.cost_j / 3600.0 if math.isfinite(rec.cost_j) else float("inf")
        if rec.algorithm == "A*":
            if rec.success:
                msg = (f"A* initial plan -> {self.nav.leg_label}: {rec.expanded} vertices expanded, "
                       f"route energy {cost_wh:.2f} Wh, {rec.runtime_ms:.1f} ms")
            else:
                msg = f"A* found NO route to {self.nav.leg_label} ({rec.expanded} vertices expanded)"
            self._event("astar", msg + label_extra)
        else:
            if rec.success:
                ref = f" (full A* from scratch: {rec.reference_astar_expanded})" if rec.reference_astar_expanded is not None else ""
                msg = (f"LPA* incremental replan [{rec.reason}]: {rec.expanded} vertices re-expanded{ref}, "
                       f"{rec.affected_vertices} affected, {rec.changed_edges} edges changed, "
                       f"{cost_wh:.2f} Wh, {rec.runtime_ms:.1f} ms")
            else:
                msg = f"LPA* replan [{rec.reason}]: NO route to {self.nav.leg_label} - vehicle will hold"
            self._event("lpa", msg)
        if rec.route_changed and rec.success:
            self.route_history.append({
                "t": round(rec.t, 2), "algorithm": rec.algorithm, "leg": self.nav.leg_label, "reason": rec.reason,
                "points": [[_f(p[0], 2), _f(p[1], 2)] for p in self.nav.route_points()],
            })
            self.route_history = self.route_history[-40:]

    # ================================================================== graph route hook
    def _leg_for(self, returning: bool):
        cfg = self.cfg
        if returning or self.planner.mission_completed or self.planner.current_wp_idx >= len(cfg.waypoints):
            return "DOCK", "Dock", (cfg.dock_x, cfg.dock_y)
        i = self.planner.current_wp_idx
        return f"WP{i + 1}", f"WP{i + 1}", tuple(cfg.waypoints[i])

    def _ensure_leg(self, pos, returning: bool) -> None:
        key, label, target = self._leg_for(returning)
        if key != self.nav.leg_key:
            reason = "mission start" if self.nav.leg_key is None else f"new leg {self.nav.leg_key} -> {key}"
            rec = self.nav.start_leg(key, label, target, pos, self.world.current_time, reason)
            self._plan_event(rec)

    def _sync_graph_environment(self, pos) -> None:
        """Push estimator outputs into the graph (inflation and energy costs) with hysteresis."""
        t = self.world.current_time
        belief = self.planner.health_pf.current_belief
        limits = self._limits(belief)

        # 1) Health-conditioned inflation (adaptive d_safe without obstacle radius)
        c = self._graph_clearance(limits, belief)
        if abs(c - self.applied_clearance) >= 0.15 and t - self.last_clear_update_t >= 1.0:
            old = self.applied_clearance
            changed = self.nav.set_clearance(c)
            self.applied_clearance = c
            self.last_clear_update_t = t
            self._event("health", f"Health-conditioned clearance {old:.2f} -> {c:.2f} m: "
                                  f"{len(changed)} edge costs changed")
            if changed:
                self._plan_event(self.nav.on_graph_changed(changed, t, "clearance update", pos))

        # 2) Energy edge-cost model (5th-pct health, estimated current, cruise speed)
        th = self._cost_theta(belief)
        cur = self.planner.dist_est.current_estimate
        v = limits.v_cruise_max
        th0, cur0, v0 = self.applied_cost
        if (t - self.last_cost_update_t >= 4.0 and (
                float(np.max(np.abs(th - th0))) >= 0.12 or float(np.linalg.norm(cur - cur0)) >= 0.10
                or abs(v - v0) >= 0.10)):
            changed = self.nav.set_cost_model(th, cur, v)
            self.applied_cost = (th.copy(), cur.copy(), v)
            self.last_cost_update_t = t
            if changed:
                rec = self.nav.on_graph_changed(
                    changed, t, "energy cost update", pos, display=False)
                if rec is not None and (rec.route_changed or not rec.success):
                    self._plan_event(rec)
                elif rec is not None:
                    self.cost_updates += 1
                    self._event("cost", f"Edge energy costs refreshed (5th-pct health "
                                        f"[{', '.join(f'{v:.2f}' for v in th)}], current "
                                        f"({cur[0]:.2f}, {cur[1]:.2f}) m/s): LPA* repaired in {rec.expanded} "
                                        f"expansions, route unchanged, {rec.cost_j / 3600.0:.2f} Wh")

    def _route_target(self, pos, default_target, mode, returning):
        """ResidentAUVPlanner hook: return the look-ahead point on the graph route."""
        self._ensure_leg(pos, returning)
        self._sync_graph_environment(pos)
        self.nav.update_position(pos)

        # A waypoint whose capture zone lies inside an obstacle's inflated region can never be
        # 'reached' (planner capture radius) -> treat it as unreachable instead of orbiting forever.
        capture_blocked = False
        if self.nav.leg_key != "DOCK" and self.nav.root is not None and self.nav.leg_target is not None:
            rx, ry = self.nav.node_xy(self.nav.root)
            capture_blocked = math.hypot(rx - self.nav.leg_target[0], ry - self.nav.leg_target[1])                 > self.planner.config.waypoint_capture_radius
        if (self.nav.leg_unreachable or capture_blocked) and self.nav.leg_key != "DOCK":
            # Inspection waypoint cannot be reached (blocked) -> skip it (mission-level decision)
            skipped = self.nav.leg_label
            self.planner.current_wp_idx += 1
            if self.planner.current_wp_idx >= len(self.cfg.waypoints):
                self.planner.mission_completed = True
            self._event("warn", f"{skipped} is inside an obstacle safety zone / unreachable on the graph - inspection waypoint skipped")
            self._ensure_leg(pos, returning)
        tgt = self.nav.lookahead(pos, LOOKAHEAD_M)
        if tgt is None:
            return (float(pos[0]), float(pos[1]))      # no route: hold position
        return tgt

    # ================================================================== stepping
    def step_once(self) -> None:
        with self.lock:
            if self.finished:
                return
            w, p = self.world, self.planner
            obs = w.step(self.u_cmd)
            out = p.step(observations=obs, remaining_energy_j=w.battery.remaining_energy,
                         reserve_energy_j=w.battery.reserve_energy, dt=w.config.dt)
            self.u_cmd = out.commanded_u
            self.last_obs, self.last_out = obs, out
            self._record(obs, out)
            self._check_events(out)

    def _record(self, obs, out) -> None:
        w, h = self.world, self.history
        t = w.current_time
        _, _, clearance = w.obstacles.check_collision(w.state.x, w.state.y, w.dynamics.radius, current_time=t)
        cert = out.certificate_result
        belief = out.health_belief
        sc = self.planner.safety_calc.config
        h["t"].append(round(t, 2))
        h["x"].append(w.state.x)
        h["y"].append(w.state.y)
        h["mx"].append(float(obs.measured_pose[0]))
        h["my"].append(float(obs.measured_pose[1]))
        h["speed"].append(float(math.hypot(w.state.u, w.state.v)))
        h["mode"].append(out.current_mode.value)
        h["remaining_wh"].append(w.battery.remaining_energy_wh)
        h["reserve_wh"].append(w.battery.reserve_energy_wh)
        # No certified return path -> return energy is undefined (not zero)
        h["return_wh"].append(cert.return_energy_wh if (cert.reason != "certificate_disabled_baseline"
                                                         and len(cert.return_path) >= 2) else None)
        h["margin_wh"].append(cert.energy_margin_wh)
        h["cert_valid"].append(bool(cert.is_valid))
        h["clearance"].append(clearance if math.isfinite(clearance) else None)
        h["d_safe"].append(out.current_d_safe)
        h["buffer"].append(out.current_d_safe - sc.r_vehicle - sc.r_obstacle_default)
        h["graph_clearance"].append(self.applied_clearance)
        h["cross_track"].append(self.nav.cross_track_error((w.state.x, w.state.y)))
        h["nav_err"].append(float(math.hypot(obs.measured_pose[0] - w.state.x, obs.measured_pose[1] - w.state.y)))
        h["mean"].append([float(v) for v in belief.mean])
        h["p05"].append([float(v) for v in belief.percentile_05])
        h["p95"].append([float(v) for v in belief.percentile_95])
        h["true"].append([float(v) for v in w.thrusters.true_health])
        h["soc"].append(w.battery.state_of_charge)
        h["power_w"].append(w.battery.last_power)
        if len(h["t"]) > HISTORY_MAX:
            for k in h:
                del h[k][: len(h[k]) - HISTORY_MAX]

    def _check_events(self, out) -> None:
        w, p, cfg = self.world, self.planner, self.cfg
        t = w.current_time
        # Mode transitions (from the existing ModeManager history)
        hist = p.mode_mgr.history
        for ev in hist[self._mode_hist_len:]:
            self._event("mode", f"Mode {ev.from_mode.value} -> {ev.to_mode.value}: {ev.reason}")
        self._mode_hist_len = len(hist)

        # Scheduled fault onset event
        if (self._fault_onset is None and w.config.fault_type != "none" and t >= w.config.fault_time):
            self._fault_onset = w.config.fault_time
            self._fault_thruster = w.config.fault_thruster
            self._fault_detected = False
            self._event("fault", f"Actuator fault active (simulator): {THRUSTER_NAMES[w.config.fault_thruster]} "
                                 f"effectiveness -> {w.config.fault_severity:.0%} ({w.config.fault_type})")
        # Detection by the particle filter (same 0.75 criterion as the benchmark metrics)
        mean = out.health_belief.mean
        if self._fault_onset is not None and not self._fault_detected and self._fault_thruster is not None:
            if mean[self._fault_thruster] < DETECTION_THRESHOLD:
                self._fault_detected = True
                self._event("health", f"Particle filter detected degradation of "
                                      f"{THRUSTER_NAMES[self._fault_thruster]} (belief mean {mean[self._fault_thruster]:.2f}); "
                                      f"detection delay {t - self._fault_onset:.1f} s")
        for i in range(4):
            if not self._degraded_flags[i] and mean[i] < DETECTION_THRESHOLD:
                self._degraded_flags[i] = True
                if i != self._fault_thruster:
                    self._event("health", f"Health belief: {THRUSTER_NAMES[i]} estimated degraded (mean {mean[i]:.2f})")
            elif self._degraded_flags[i] and mean[i] > 0.85:
                self._degraded_flags[i] = False

        if w.collision_occurred and not self.collision_logged:
            self.collision_logged = True
            self._event("alarm", f"COLLISION with {w.collision_id}")

        # Mission energy feasibility (predicted), once per second
        if t - self.mission_energy["t"] >= 1.0:
            self.mission_energy = self._mission_energy(out)

        # Termination (same docking criterion as ScenarioRunner)
        d_dock = math.hypot(w.state.x - cfg.dock_x, w.state.y - cfg.dock_y)
        if out.current_mode == PlannerMode.RETURN and d_dock < cfg.dock_radius and t > 5.0:
            self.finished = "DOCKED"
            self.running = False
            self._event("success", f"Docked at t={t:.1f} s with {w.battery.remaining_energy_wh:.1f} Wh remaining "
                                   f"({w.battery.remaining_energy_wh - w.battery.reserve_energy_wh:.1f} Wh above reserve)")
        elif w.battery.state_of_charge <= 0.01:
            self.finished = "BATTERY DEPLETED"
            self.running = False
            self._event("alarm", "Battery depleted - mission lost")
        elif t >= 900.0:
            self.finished = "TIME LIMIT"
            self.running = False
            self._event("warn", "Live session time limit (900 s) reached")

    def _mission_energy(self, out) -> Dict[str, Any]:
        """Predicted energy to finish the remaining inspection legs and return to dock."""
        w, p, cfg = self.world, self.planner, self.cfg
        pts = [(w.state.x, w.state.y)] if self.last_obs is None else [
            (float(self.last_obs.measured_pose[0]), float(self.last_obs.measured_pose[1]))]
        pts += self.nav.route_points()
        if not (p.mode_mgr.returning_to_dock or p.mission_completed):
            pts += [tuple(wp) for wp in cfg.waypoints[p.current_wp_idx + 1:]]
            pts += [(cfg.dock_x, cfg.dock_y)]
        belief = out.health_belief if p.config.enable_health_aware_mpc else None
        e_j, _ = p.certificate.energy_model.estimate_path_energy(
            path_points=pts, cruise_speed=out.limits.v_cruise_max, belief=belief,
            estimated_current=p.dist_est.current_estimate)
        avail = w.battery.remaining_energy_wh - w.battery.reserve_energy_wh
        req = e_j / 3600.0
        return {"required_wh": req, "available_wh": avail, "feasible": bool(avail - req >= 0.0),
                "t": w.current_time}

    def _return_route_clearance(self, path) -> Optional[float]:
        """Min surface clearance (m) along the certified return route against obstacles known to the
        planner (map structures + sonar tracks, current estimated positions). Planner-side data only."""
        if not path or len(path) < 2:
            return None
        p = self.planner
        r_v = p.safety_calc.config.r_vehicle
        obs = [(st.x, st.y, st.radius) for st in p.static_structures if st.structure_type != "dock"]
        obs += [(float(tr.position[0]), float(tr.position[1]), float(tr.radius)) for tr in p.tracker.get_tracks()]
        if not obs:
            return None
        pts = []
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.5))
            pts += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
        pts.append(tuple(path[-1]))
        P = np.asarray(pts)
        best = float("inf")
        for ox, oy, r in obs:
            d = float(np.min(np.hypot(P[:, 0] - ox, P[:, 1] - oy))) - r - r_v
            best = min(best, d)
        return best

    # ================================================================== control API
    def start(self) -> None:
        with self.lock:
            if not self.finished:
                self.running = True
                self._event("info", "Simulation started" if self.world.current_time == 0 else "Simulation resumed")

    def pause(self) -> None:
        with self.lock:
            if self.running:
                self.running = False
                self._event("info", "Simulation paused")

    def set_speed(self, speed: float) -> None:
        with self.lock:
            self.speed = float(min(max(speed, 0.1), 16.0))

    # ---------------------------------------------------------------- obstacles
    def add_obstacle(self, x: float, y: float, radius: float = 1.5) -> Dict[str, Any]:
        with self.lock:
            radius = float(min(max(radius, 0.5), 4.0))
            if not self.nav.in_domain(x, y):
                return {"ok": False, "error": "Outside the navigation graph domain"}
            w = self.world
            if math.hypot(x - w.state.x, y - w.state.y) < radius + w.dynamics.radius + 0.5:
                return {"ok": False, "error": "Too close to the vehicle - place it further away"}
            oid = f"obstacle_{self._next_obs_id}"
            self._next_obs_id += 1
            # Physical obstacle in the simulated world (collision + sonar detection)
            w.obstacles.add_dynamic_obstacle(DynamicObstacle(
                id=oid, radius=radius, x=float(x), y=float(y), vx=0.0, vy=0.0,
                motion_type="constant_velocity", active_from=0.0))
            self.user_obstacles[oid] = UserObstacle(oid, float(x), float(y), radius, w.current_time)
            # Operator hazard report -> navigation graph
            before = set(self.nav.graph.blocked_nodes)
            changed = self.nav.add_operator_obstacle(oid, float(x), float(y), radius)
            newly = len(set(self.nav.graph.blocked_nodes) - before)
            self._event("obstacle", f"{oid} placed at ({x:.1f}, {y:.1f}) m, r={radius:.1f} m -> "
                                    f"{newly} vertices blocked, {len(changed)} directed edge costs changed")
            pos = self._nav_position()
            rec = self.nav.on_graph_changed(changed, w.current_time, f"{oid} placed", pos)
            if rec is not None and rec.route_invalidated:
                self._event("alarm", f"Current route INVALIDATED by {oid}")
            self._plan_event(rec)
            return {"ok": True, "id": oid, "blocked_vertices": newly, "changed_edges": len(changed),
                    "replanned": rec is not None and rec.algorithm == "LPA*",
                    "route_invalidated": bool(rec.route_invalidated) if rec else False}

    def remove_obstacle(self, obstacle_id: Optional[str] = None, x: Optional[float] = None,
                        y: Optional[float] = None, max_dist: float = 3.5) -> Dict[str, Any]:
        with self.lock:
            if obstacle_id is None and x is not None and y is not None:
                best, best_d = None, float("inf")
                for o in self.user_obstacles.values():
                    d = math.hypot(o.x - x, o.y - y) - o.radius
                    if d < best_d:
                        best, best_d = o.id, d
                if best is None or best_d > max_dist:
                    return {"ok": False, "error": "No placed obstacle near that point"}
                obstacle_id = best
            if obstacle_id not in self.user_obstacles:
                return {"ok": False, "error": "Unknown obstacle"}
            return self._remove_obstacles([obstacle_id])

    def clear_obstacles(self) -> Dict[str, Any]:
        with self.lock:
            if not self.user_obstacles:
                return {"ok": True, "removed": 0}
            return self._remove_obstacles(list(self.user_obstacles.keys()))

    def _remove_obstacles(self, ids: List[str]) -> Dict[str, Any]:
        for oid in ids:
            self.world.obstacles.remove_dynamic_obstacle(oid)
            self.user_obstacles.pop(oid, None)
        changed = self.nav.remove_operator_obstacles(ids)
        self._event("obstacle", f"Removed {', '.join(ids)} -> {len(changed)} directed edge costs changed")
        rec = self.nav.on_graph_changed(changed, self.world.current_time, "obstacle removed", self._nav_position())
        self._plan_event(rec)
        return {"ok": True, "removed": len(ids), "changed_edges": len(changed)}

    # ---------------------------------------------------------------- edge closures (click an edge)
    def _vid(self, n) -> str:
        return f"v({n[0]},{n[1]})"

    def _node_of(self, idx: int):
        W = self.nav.width
        return (int(idx) % W, int(idx) // W)

    def _motion_dir(self):
        """Direction of travel from the measured pose/velocity (planner-side information)."""
        if self.last_obs is None:
            return None
        psi = float(self.last_obs.measured_pose[2])
        u, v = float(self.last_obs.measured_vel[0]), float(self.last_obs.measured_vel[1])
        vx, vy = u * math.cos(psi) - v * math.sin(psi), u * math.sin(psi) + v * math.cos(psi)
        if math.hypot(vx, vy) < 0.05:
            return (math.cos(psi), math.sin(psi))
        return (vx, vy)

    def block_edge(self, a_idx: int, b_idx: int) -> Dict[str, Any]:
        """Close the graph edge between two vertex indices (both directions) and replan with LPA*."""
        with self.lock:
            nav, t = self.nav, self.world.current_time
            u, v = self._node_of(a_idx), self._node_of(b_idx)
            if not (nav.graph.is_in_bounds(u) and nav.graph.is_in_bounds(v) and nav.is_lattice_edge(u, v)):
                return {"ok": False, "error": "Not an edge of the navigation graph"}
            if any({e[0], e[1]} == {u, v} for e in nav.manual_closures):
                return {"ok": False, "error": f"Edge {self._vid(u)}-{self._vid(v)} is already closed"}
            on_route = nav.route_uses_edge(u, v)
            pos = self._nav_position()
            changed, back = nav.close_edge(u, v, pos, self._motion_dir())
            self._event("obstacle", f"Dynamic obstacle introduced on edge {self._vid(u)} -> {self._vid(v)}")
            self._event("obstacle", f"Edge marked unavailable: {len(changed)} directed edges "
                                    f"({self._vid(u)}->{self._vid(v)} and reverse) now impassable")
            self._event("alarm" if on_route else "info",
                        "Current route affected (edge lies on the planned route)" if on_route
                        else "Edge is not on the current route")
            if back is not None:
                self._event("alarm", f"AUV was traversing this edge - safe interruption: re-planning from "
                                     f"{self._vid(back)} (the vertex behind the vehicle)")
            rec = None
            if changed:
                self._event("lpa", "LPA* incremental replanning initiated")
                rec = nav.on_graph_changed(changed, t, f"edge {self._vid(u)}-{self._vid(v)} closed", pos)
                self._plan_event(rec)
                self._edge_outcome_events(rec)
            return {"ok": True, "edge": [int(a_idx), int(b_idx)], "on_route": on_route,
                    "changed_edges": len(changed), "back_off_vertex": None if back is None else list(back),
                    "replanned": rec is not None and rec.algorithm == "LPA*",
                    "route_changed": bool(rec and rec.route_changed), "route_found": bool(rec and rec.success)}

    def _edge_outcome_events(self, rec) -> None:
        if rec is None:
            return
        if rec.route_invalidated:
            self._event("alarm", "Previous route invalidated")
        if not rec.success:
            self._event("alarm", f"No valid route available to {self.nav.leg_label} - vehicle holds position")
        elif rec.route_changed:
            self._event("lpa", f"Alternative path found: {len(self.nav.route) - 1} edges, "
                               f"{rec.cost_j / 3600.0:.2f} Wh predicted")
            self._event("success", "AUV following updated route")
        else:
            self._event("info", "Route unchanged (LPA* confirmed it is still optimal)")

    def unblock_edge(self, a_idx: int, b_idx: int) -> Dict[str, Any]:
        with self.lock:
            nav = self.nav
            u, v = self._node_of(a_idx), self._node_of(b_idx)
            if not any({e[0], e[1]} == {u, v} for e in nav.manual_closures):
                return {"ok": False, "error": "That edge was not closed by the operator"}
            changed = nav.open_edge(u, v)
            costs = [nav.graph.get_cost(u, v), nav.graph.get_cost(v, u)]
            self._event("obstacle", f"Edge restored {self._vid(u)} <-> {self._vid(v)}: original costs "
                                    f"{costs[0]:.0f} J / {costs[1]:.0f} J reinstated")
            rec = None
            if changed:
                self._event("lpa", "LPA* incremental replanning initiated")
                rec = nav.on_graph_changed(changed, self.world.current_time,
                                           f"edge {self._vid(u)}-{self._vid(v)} restored", self._nav_position())
                self._plan_event(rec)
                self._edge_outcome_events(rec)
            return {"ok": True, "changed_edges": len(changed), "route_changed": bool(rec and rec.route_changed)}

    def edge_info(self, a_idx: int, b_idx: int) -> Dict[str, Any]:
        """Read-only: directed costs and status of one lattice edge (for hover tooltips)."""
        with self.lock:
            nav = self.nav
            u, v = self._node_of(a_idx), self._node_of(b_idx)
            if not (nav.graph.is_in_bounds(u) and nav.graph.is_in_bounds(v) and nav.is_lattice_edge(u, v)):
                return {"ok": False, "error": "Not an edge of the navigation graph"}
            c_uv, c_vu = nav.graph.get_cost(u, v), nav.graph.get_cost(v, u)
            closed = any({e[0], e[1]} == {u, v} for e in nav.manual_closures)
            return {"ok": True, "u": list(u), "v": list(v), "cost_uv_j": _f(c_uv, 1), "cost_vu_j": _f(c_vu, 1),
                    "length_m": _f(math.hypot(u[0] - v[0], u[1] - v[1]) * nav.cell, 2),
                    "closed_by_operator": closed,
                    "blocked_by_obstacle": (not closed) and (c_uv == float("inf") or c_vu == float("inf")),
                    "on_route": nav.route_uses_edge(u, v)}

    def clear_edge_closures(self) -> Dict[str, Any]:
        with self.lock:
            nav, W = self.nav, self.nav.width
            edges = list(nav.manual_closures)
            for u, v in edges:
                self.unblock_edge(u[1] * W + u[0], v[1] * W + v[0])
            return {"ok": True, "restored": len(edges)}

    def _nav_position(self):
        if self.last_obs is not None:
            return (float(self.last_obs.measured_pose[0]), float(self.last_obs.measured_pose[1]))
        return (self.world.state.x, self.world.state.y)

    # ---------------------------------------------------------------- faults
    def apply_live_settings(self, settings: Dict[str, Dict[str, Any]]) -> None:
        with self.lock:
            for k in ("actuator", "battery", "sensor"):
                if k in settings:
                    self.live_settings[k] = {**self.live_settings[k], **settings[k]}
            self._apply_live_settings_locked()

    def _apply_live_settings_locked(self) -> None:
        w = self.world
        s = self.live_settings
        # ---- actuator
        a = s["actuator"]
        if a.get("manual"):
            sig = ("manual", int(a["thruster"]), round(float(a["severity"]), 3), str(a["profile"]))
        elif a.get("scheduled") and self.scheduled_fault["type"] != "none":
            sig = ("scheduled",)
        else:
            sig = ("none",)
        if sig != self.applied_live["actuator"]:
            if sig[0] == "manual":
                _, thr, sev, prof = sig
                w.schedule_actuator_fault(thr, sev, prof, onset_time=w.current_time)
                self._fault_onset, self._fault_thruster, self._fault_detected = None, None, False
                self._event("fault", f"Operator injected actuator fault: {THRUSTER_NAMES[thr]} -> "
                                     f"{sev:.0%} effectiveness ({prof})")
            elif sig[0] == "scheduled":
                f = self.scheduled_fault
                w.schedule_actuator_fault(f["thruster"], f["severity"], f["type"], onset_time=f["time"],
                                          fouling_rate=f["fouling_rate"])
                self._fault_onset, self._fault_thruster, self._fault_detected = None, None, False
                if self.applied_live["actuator"] is not None:
                    self._event("fault", f"Scenario fault schedule enabled ({f['type']}, "
                                         f"{THRUSTER_NAMES[f['thruster']]}, onset {f['time']:.0f} s)")
            else:
                if self.applied_live["actuator"] is not None:
                    w.clear_actuator_fault()
                    self._fault_onset, self._fault_thruster = None, None
                    self._event("fault", "Actuator fault cleared - all thrusters at 100% effectiveness (simulator)")
                else:
                    w.clear_actuator_fault()
            self.applied_live["actuator"] = sig

        # ---- battery degradation
        b = s["battery"]
        bsig = ("on", round(float(b["charge_loss"]), 3), round(float(b["loss_multiplier"]), 3)) if b.get("enabled") else ("off",)
        prev = self.applied_live["battery"]
        if bsig != prev:
            bat = w.battery
            if bsig[0] == "on":
                if prev is None or prev[0] == "off":
                    lost = bat.apply_degradation(bsig[1], bsig[2])
                    self._event("fault", f"Battery degradation: {lost / 3600.0:.1f} Wh of stored charge lost, "
                                         f"consumption x{bsig[2]:.2f}")
                else:
                    bat.loss_multiplier = max(1.0, bsig[2])
                    self._event("fault", f"Battery degradation: consumption multiplier now x{bsig[2]:.2f}")
            else:
                if prev is not None:
                    bat.clear_degradation()
                    self._event("fault", "Battery degradation disabled (lost charge is not recovered)")
            self.applied_live["battery"] = bsig

        # ---- sensor fault
        se = s["sensor"]
        ssig = ("on", str(se["type"]), round(float(se["severity"]), 3)) if se.get("enabled") else ("off",)
        if ssig != self.applied_live["sensor"]:
            sens = w.sensors
            if ssig[0] == "on":
                sev = min(max(ssig[2], 0.0), 1.0)
                if ssig[1] == "sonar":
                    sens.set_degradation(sonar_range_factor=1.0 - 0.7 * sev, sonar_noise_factor=1.0 + 4.0 * sev)
                    self._event("fault", f"Sonar degraded: range {sens.config.sonar_max_range:.1f} m, "
                                         f"noise x{1.0 + 4.0 * sev:.1f}")
                else:
                    sens.set_degradation(nav_noise_factor=1.0 + 9.0 * sev)
                    self._event("fault", f"DVL/IMU navigation sensors degraded: noise x{1.0 + 9.0 * sev:.1f}")
            else:
                sens.set_degradation()
                if self.applied_live["sensor"] is not None:
                    self._event("fault", "Sensor fault cleared - nominal sensor noise and sonar range")
            self.applied_live["sensor"] = ssig

    # ================================================================== snapshots
    def graph_payload(self) -> Dict[str, Any]:
        with self.lock:
            cfg = self.cfg
            topo = dict(self._topology)
            topo.update({
                "version": self.version,
                "scenario": self.scenario, "scenario_name": self.scenario_name, "method": self.method,
                "dock": [cfg.dock_x, cfg.dock_y], "dock_radius": cfg.dock_radius,
                "start": [cfg.init_x, cfg.init_y],
                "waypoints": [[float(a), float(b)] for a, b in cfg.waypoints],
                "structures": [[float(s[0]), float(s[1]), float(s[2]), str(s[3])] for s in cfg.structures],
                "pipeline": [[float(a), float(b)] for a, b in cfg.pipeline_points],
                "thruster_positions": [list(map(float, p)) for p in self.world.thrusters.config.positions],
                "thruster_angles": [float(a) for a in self.world.thrusters.config.angles],
                "thruster_names": THRUSTER_NAMES,
                "vehicle_radius": float(self.world.dynamics.radius),
            })
            return topo

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            w, p, nav, cfg = self.world, self.planner, self.nav, self.cfg
            out = self.last_out
            belief = out.health_belief if out else p.health_pf.current_belief
            sigma = float(np.sqrt(np.mean(np.diag(belief.covariance))))
            u = np.clip(self.u_cmd, w.thrusters.u_min, w.thrusters.u_max)
            eff = w.thrusters.true_health * u
            blocked_nodes, blocked_edges = nav.blocked_state(self._topology["edges"])
            W = nav.width
            rp = nav.last_plan
            cert = out.certificate_result if out else None
            mode = out.current_mode.value if out else "MISSION"
            inval = None
            if nav.invalidated_route_pts and nav.invalidated_at is not None:
                age = w.current_time - nav.invalidated_at
                if age < 8.0:
                    inval = {"points": [[_f(a, 2), _f(b, 2)] for a, b in nav.invalidated_route_pts], "age": _f(age, 2)}

            moving = []
            tracks = {tr.id: tr for tr in p.tracker.get_tracks()}
            for o in w.obstacles.dynamic_obstacles:
                if o.id in self.user_obstacles:
                    continue
                tr = tracks.get(o.id)
                moving.append({
                    "id": o.id, "x": _f(o.x, 2), "y": _f(o.y, 2), "r": _f(o.radius, 2),
                    "vx": _f(o.vx, 3), "vy": _f(o.vy, 3), "active": w.current_time >= o.active_from,
                    "tracked": None if tr is None else {"x": _f(tr.position[0], 2), "y": _f(tr.position[1], 2),
                                                         "unc": _f(tr.position_uncertainty_radius, 2)},
                })
            users = []
            for o in self.user_obstacles.values():
                users.append({"id": o.id, "x": _f(o.x, 2), "y": _f(o.y, 2), "r": _f(o.radius, 2),
                              "inflated": _f(o.radius + self.applied_clearance, 2),
                              "sonar_tracked": o.id in tracks})

            act = self.applied_live["actuator"] or ("none",)
            snap = {
                "version": self.version, "t": _f(w.current_time, 2), "running": self.running,
                "finished": self.finished, "speed": self.speed, "realtime_factor": _f(self.realtime_factor, 2),
                "scenario": self.scenario, "method": self.method, "seed": self.seed,
                "auv": {"x": _f(w.state.x), "y": _f(w.state.y), "psi": _f(w.state.psi, 4),
                        "u": _f(w.state.u), "v": _f(w.state.v), "r": _f(w.state.r),
                        "speed": _f(math.hypot(w.state.u, w.state.v)),
                        "mx": _f(self.last_obs.measured_pose[0]) if self.last_obs is not None else None,
                        "my": _f(self.last_obs.measured_pose[1]) if self.last_obs is not None else None},
                "mode": mode,
                "leg": {"label": nav.leg_label, "target": list(nav.leg_target) if nav.leg_target else None,
                        "wp_index": p.current_wp_idx, "n_wp": len(cfg.waypoints),
                        "returning": bool(p.mode_mgr.returning_to_dock)},
                "route": {"nodes": [n[1] * W + n[0] for n in nav.route],
                          "points": [[_f(a, 2), _f(b, 2)] for a, b in nav.route_points()],
                          "kind": nav.route_kind, "cost_wh": _f(nav.route_cost_j / 3600.0, 3),
                          "unreachable": nav.leg_unreachable},
                "invalidated": inval,
                "explored": {"nodes": [n[1] * W + n[0] for n in (rp.explored if rp else [])],
                             "algorithm": rp.algorithm if rp else None},
                "blocked_nodes": blocked_nodes, "blocked_edges": blocked_edges,
                "plan": None if rp is None else {
                    "algorithm": rp.algorithm, "reason": rp.reason, "t": _f(rp.t, 1), "expanded": rp.expanded,
                    "cost_wh": _f(rp.cost_j / 3600.0, 3), "runtime_ms": _f(rp.runtime_ms, 2),
                    "affected": rp.affected_vertices, "changed_edges": rp.changed_edges,
                    "ref_expanded": rp.reference_astar_expanded, "match": rp.cost_matches_reference,
                    "invalidated": rp.route_invalidated, "success": rp.success},
                "plan_counts": {"astar": nav.n_astar, "lpa": nav.n_lpa},
                "graph_clearance": _f(self.applied_clearance, 2),
                "d_safe": _f(out.current_d_safe, 3) if out else None,
                "cert": None if cert is None else {
                    "valid": bool(cert.is_valid), "reason": cert.reason,
                    "enabled": cert.reason != "certificate_disabled_baseline",
                    "remaining_wh": _f(cert.remaining_energy_joules / 3600.0, 2),
                    "reserve_wh": _f(cert.reserve_energy_joules / 3600.0, 2),
                    "return_wh": _f(cert.return_energy_wh, 2),
                    "margin_wh": _f(cert.energy_margin_wh, 2),
                    "slack_wh": _f(p.certificate.margin_slack / 3600.0, 3),
                    "min_clearance": _f(self._return_route_clearance(cert.return_path), 2),
                    "search_min_clearance": _f(cert.min_predicted_clearance, 2),
                    "eta_s": _f(cert.estimated_return_time_sec, 1),
                    "path": [[_f(a, 2), _f(b, 2)] for a, b in cert.return_path]},
                "battery": {"soc": _f(w.battery.state_of_charge, 4), "remaining_wh": _f(w.battery.remaining_energy_wh, 2),
                            "reserve_wh": _f(w.battery.reserve_energy_wh, 2),
                            "capacity_wh": _f(w.battery.capacity_joules / 3600.0, 1),
                            "power_w": _f(w.battery.last_power, 1),
                            "consumed_wh": _f(w.battery.energy_consumed / 3600.0, 2),
                            "degraded": bool(w.battery.degradation_active),
                            "loss_multiplier": _f(w.battery.loss_multiplier, 2),
                            "lost_wh": _f(w.battery.energy_lost_to_degradation / 3600.0, 2)},
                "mission_energy": {k: (_f(v, 2) if isinstance(v, float) else v)
                                   for k, v in self.mission_energy.items() if k != "t"},
                "health": {"mean": [_f(v) for v in belief.mean], "p05": [_f(v) for v in belief.percentile_05],
                           "p95": [_f(v) for v in belief.percentile_95], "sigma": _f(sigma, 4),
                           "true": [_f(v) for v in w.thrusters.true_health],
                           "threshold": DETECTION_THRESHOLD},
                "thrusters": {"cmd": [_f(v, 2) for v in u], "effective": [_f(v, 2) for v in eff],
                              "u_max": w.thrusters.u_max},
                "limits": None if out is None else {"a_evade": _f(out.limits.a_evade), "v_cruise": _f(out.limits.v_cruise_max)},
                "faults": {
                    "actuator": {"mode": act[0], "active": w.config.fault_type != "none" and w.current_time >= w.config.fault_time,
                                 "pending": w.config.fault_type != "none" and w.current_time < w.config.fault_time,
                                 "thruster": int(w.config.fault_thruster), "severity": _f(w.config.fault_severity, 2),
                                 "profile": w.config.fault_type, "onset": _f(w.config.fault_time, 1),
                                 "detected": self._fault_detected},
                    "battery": {"active": bool(w.battery.degradation_active)},
                    "sensor": {"sonar": bool(w.sensors.sonar_degraded), "nav": bool(w.sensors.nav_degraded)},
                },
                "sensors": {"sonar_range": _f(w.sensors.config.sonar_max_range, 1),
                            "sonar_nominal": _f(w.sensors.nominal_config.sonar_max_range, 1),
                            "nav_noise_factor": _f(w.sensors.config.vel_noise_std / w.sensors.nominal_config.vel_noise_std, 2)},
                "obstacles": {"user": users, "moving": moving},
                "closed_edges": [[a[1] * W + a[0], b[1] * W + b[0]] for a, b in nav.manual_closures],
                "visited": [n[1] * W + n[0] for n in nav.visited[-300:]],
                "graph_pos": (lambda gp: None if gp is None else {
                    "from": gp["from"][1] * W + gp["from"][0], "to": gp["to"][1] * W + gp["to"][0],
                    "frac": _f(gp["frac"], 3), "offset": _f(gp["offset"], 2), "x": _f(gp["x"], 3), "y": _f(gp["y"], 3)})(
                    nav.graph_position(self._nav_position())),
                "back_off_vertex": None if nav.forced_vertex is None else nav.forced_vertex[1] * W + nav.forced_vertex[0],
                "clearance": _f(self.history["clearance"][-1], 2) if self.history["clearance"] else None,
                "min_clearance": _f(w.min_clearance_recorded, 2),
                "collision": bool(w.collision_occurred),
                "cross_track": _f(self.history["cross_track"][-1], 3) if self.history["cross_track"] else None,
                "events": self.events[-12:],
            }
            return snap

    def history_copy(self) -> Dict[str, Any]:
        with self.lock:
            h = {k: list(v) for k, v in self.history.items()}
            h["routes"] = [dict(r) for r in self.route_history]
            h["events"] = list(self.events)
            h["fault_onset"] = self._fault_onset
            h["fault_thruster"] = self._fault_thruster
            h["user_obstacles"] = [{"id": o.id, "x": o.x, "y": o.y, "r": o.radius, "t": o.t_placed}
                                   for o in self.user_obstacles.values()]
            h["structures"] = [list(s) for s in self.cfg.structures]
            h["waypoints"] = [list(wp) for wp in self.cfg.waypoints]
            h["dock"] = [self.cfg.dock_x, self.cfg.dock_y]
            h["thruster_names"] = THRUSTER_NAMES
            return h

    # ================================================================== background loop
    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="live-auv-engine", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop = True

    def _loop(self) -> None:
        wall0, sim0, was_running = None, 0.0, False
        rf_wall, rf_sim = time.perf_counter(), 0.0
        while not self._stop:
            with self.lock:
                running = self.running and not self.finished
                speed = self.speed
                sim_t = self.world.current_time
                dt = self.world.config.dt
            if not running:
                was_running = False
                self.realtime_factor = 0.0
                time.sleep(0.03)
                continue
            now = time.perf_counter()
            if not was_running or wall0 is None:
                wall0, sim0, was_running = now, sim_t, True
                rf_wall, rf_sim = now, sim_t
            target = sim0 + (now - wall0) * speed
            if target - sim_t > 1.0:                       # cannot keep up: re-base, run flat out
                wall0, sim0 = now, sim_t
                target = sim_t + dt
            n = 0
            while sim_t + 1e-9 < target and n < 10 and not self._stop:
                self.step_once()
                time.sleep(0)                      # yield GIL + lock so API requests are never starved
                with self.lock:
                    sim_t = self.world.current_time
                    if not self.running or self.finished:
                        break
                n += 1
            if now - rf_wall >= 1.0:
                self.realtime_factor = (sim_t - rf_sim) / (now - rf_wall)
                rf_wall, rf_sim = now, sim_t
            # Speed changes take effect smoothly
            with self.lock:
                if self.speed != speed:
                    wall0, sim0 = time.perf_counter(), self.world.current_time
            time.sleep(0.004 if n else 0.01)
