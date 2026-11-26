"""Headless scenario execution and trajectory recording engine."""

from __future__ import annotations
from dataclasses import dataclass, field
import os
import re
import yaml
import numpy as np

from resident_auv.sim.world import SubseaWorld, SimulationConfig
from resident_auv.sim.obstacles import DynamicObstacle, StaticStructure
from resident_auv.sim.battery import BatteryConfig
from resident_auv.sim.currents import CurrentConfig
from resident_auv.experiments.baselines import get_planner_for_method, BaselineType
from resident_auv.experiments.metrics import ExperimentMetrics, compute_metrics_from_log


@dataclass
class SimulationLog:
    """Full recorded trajectory and telemetry log of an executed simulation run."""
    scenario_name: str
    method_name: str
    config: SimulationConfig
    times: list[float] = field(default_factory=list)
    
    # Ground truth vehicle state
    auv_x: list[float] = field(default_factory=list)
    auv_y: list[float] = field(default_factory=list)
    auv_psi: list[float] = field(default_factory=list)
    auv_u: list[float] = field(default_factory=list)
    auv_v: list[float] = field(default_factory=list)
    auv_r: list[float] = field(default_factory=list)
    
    # Ground truth vs Estimated health
    true_health: list[list[float]] = field(default_factory=list)      # Simulator truth only
    estimated_health: list[list[float]] = field(default_factory=list)  # Posterior mean
    p05_health: list[list[float]] = field(default_factory=list)        # 5th percentile
    p95_health: list[list[float]] = field(default_factory=list)        # 95th percentile
    belief_entropy: list[float] = field(default_factory=list)
    
    # Current ground truth vs estimate
    true_current: list[list[float]] = field(default_factory=list)
    est_current: list[list[float]] = field(default_factory=list)
    
    # Safety and Capability
    min_clearances: list[float] = field(default_factory=list)
    d_safe_history: list[float] = field(default_factory=list)
    a_evade_history: list[float] = field(default_factory=list)
    
    # Return certificate
    cert_valid: list[bool] = field(default_factory=list)
    cert_margin_wh: list[float] = field(default_factory=list)
    cert_reason: list[str] = field(default_factory=list)
    cert_latest_return_path: list[tuple[float, float]] = field(default_factory=list)
    
    # Mode and Planner
    planner_modes: list[str] = field(default_factory=list)
    solver_latencies: list[float] = field(default_factory=list)
    replan_events: list[dict] = field(default_factory=list)
    
    # Energy and Actuators
    commanded_u: list[list[float]] = field(default_factory=list)
    power_watts: list[float] = field(default_factory=list)
    remaining_energy: list[float] = field(default_factory=list)
    reserve_energy: list[float] = field(default_factory=list)
    energy_consumed: list[float] = field(default_factory=list)
    battery_soc: list[float] = field(default_factory=list)
    
    # Obstacles ground truth positions at each step: list of dicts {id: [x, y]}
    obstacles_positions: list[dict[str, list[float]]] = field(default_factory=list)
    
    # Terminal flags
    world_collision_flag: bool = False
    waypoints_reached: int = 0
    metrics: ExperimentMetrics | None = None


class ScenarioRunner:
    """Executes headless simulations from YAML scenarios and records full reproducibility logs."""

    @staticmethod
    def load_scenario_yaml(yaml_path: str) -> tuple[dict, SimulationConfig]:
        """Parse scenario parameters from a YAML file."""
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        sim_dict = data.get("simulation", {})
        fault_dict = data.get("fault", {})
        
        cfg = SimulationConfig(
            dt=float(sim_dict.get("dt", 0.1)),
            total_time=float(sim_dict.get("total_time", 80.0)),
            seed=int(sim_dict.get("seed", 42)),
            init_x=float(sim_dict.get("init_x", 2.0)),
            init_y=float(sim_dict.get("init_y", 2.0)),
            init_psi=float(sim_dict.get("init_psi", 0.0)),
            dock_x=float(sim_dict.get("dock_x", 0.0)),
            dock_y=float(sim_dict.get("dock_y", 0.0)),
            dock_radius=float(sim_dict.get("dock_radius", 1.2)),
            waypoints=[(float(w[0]), float(w[1])) for w in data.get("waypoints", [])],
            structures=[(float(s[0]), float(s[1]), float(s[2]), str(s[3])) for s in data.get("structures", [])],
            fault_type=str(fault_dict.get("fault_type", "none")),
            fault_time=float(fault_dict.get("onset_time", 30.0)),
            fault_thruster=int(fault_dict.get("primary_thruster", 2)),
            fault_severity=float(fault_dict.get("severity", 0.5)),
            fouling_rate=float(fault_dict.get("fouling_rate", 0.015)),
            ambiguous_thruster_2=int(fault_dict.get("secondary_thruster", 0)),
        )
        return data, cfg

    @staticmethod
    def build_world(raw_data: dict, cfg: SimulationConfig) -> SubseaWorld:
        """Construct the SubseaWorld for a scenario (battery, current, dynamic obstacles from YAML)."""
        # Setup SubseaWorld
        world = SubseaWorld(cfg)
        
        # Override battery settings if provided in YAML
        if "battery" in raw_data:
            b_data = raw_data["battery"]
            world.battery.config = BatteryConfig(
                capacity_wh=float(b_data.get("capacity_wh", 50.0)),
                initial_soc=float(b_data.get("initial_soc", 1.0)),
                reserve_fraction=float(b_data.get("reserve_fraction", 0.20)),
                p_hotel=float(b_data.get("p_hotel", 25.0)),
                k_thrust=float(b_data.get("k_thrust", 0.85)),
            )
            world.battery.reset()

        # Override ocean current settings if provided in YAML
        if "current" in raw_data:
            c_data = raw_data["current"]
            world.currents.config = CurrentConfig(
                v_base_x=float(c_data.get("v_base_x", 0.20)),
                v_base_y=float(c_data.get("v_base_y", 0.15)),
                gust_tau=float(c_data.get("gust_tau", 8.0)),
                gust_sigma=float(c_data.get("gust_sigma", 0.06)),
                seed=cfg.seed,
            )
            world.currents.set_base_current(
                float(c_data.get("v_base_x", 0.20)),
                float(c_data.get("v_base_y", 0.15)),
            )

        # Add dynamic obstacles from YAML
        for obs_data in raw_data.get("dynamic_obstacles", []):
            world.obstacles.add_dynamic_obstacle(DynamicObstacle(
                id=obs_data["id"],
                radius=float(obs_data.get("radius", 1.5)),
                x=float(obs_data.get("x", 20.0)),
                y=float(obs_data.get("y", 0.0)),
                vx=float(obs_data.get("vx", 0.0)),
                vy=float(obs_data.get("vy", 0.4)),
                motion_type=obs_data.get("motion_type", "constant_velocity"),
                active_from=float(obs_data.get("active_from", 0.0)),
                sin_amplitude=float(obs_data.get("sin_amplitude", 2.0)),
                sin_period=float(obs_data.get("sin_period", 20.0)),
            ))

        return world

    @classmethod
    def run(
        cls,
        scenario_yaml_path: str | None = None,
        scenario_dict: dict | None = None,
        sim_config: SimulationConfig | None = None,
        method: str | BaselineType = "proposed",
        override_seed: int | None = None,
        save_result: bool = False,
        results_dir: str = "results",
    ) -> SimulationLog:
        """Execute a complete simulation run and return the recorded trajectory log."""
        if scenario_yaml_path is not None:
            raw_data, cfg = cls.load_scenario_yaml(scenario_yaml_path)
            scenario_name = raw_data.get("name", os.path.basename(scenario_yaml_path))
        else:
            raw_data = scenario_dict or {}
            cfg = sim_config or SimulationConfig()
            scenario_name = raw_data.get("name", "Custom Scenario")

        if override_seed is not None:
            cfg.seed = override_seed

        world = cls.build_world(raw_data, cfg)

        # Setup Planner for selected method
        planner = get_planner_for_method(
            method=method,
            dock_pos=(cfg.dock_x, cfg.dock_y),
            waypoints=cfg.waypoints,
            static_structures=world.obstacles.static_structures,
        )

        log = SimulationLog(
            scenario_name=scenario_name,
            method_name=str(method),
            config=cfg,
        )

        dt = cfg.dt
        total_steps = int(round(cfg.total_time / dt))
        u_cmd = np.zeros(world.thrusters.num_thrusters)

        for step in range(total_steps):
            # 1. Physics simulation step
            obs = world.step(u_cmd)
            t = world.current_time

            # 2. Planner step
            step_out = planner.step(
                observations=obs,
                remaining_energy_j=world.battery.remaining_energy,
                reserve_energy_j=world.battery.reserve_energy,
                dt=dt,
            )
            u_cmd = step_out.commanded_u

            # 3. Record Telemetry
            log.times.append(t)
            log.auv_x.append(world.state.x)
            log.auv_y.append(world.state.y)
            log.auv_psi.append(world.state.psi)
            log.auv_u.append(world.state.u)
            log.auv_v.append(world.state.v)
            log.auv_r.append(world.state.r)
            
            log.true_health.append(list(world.thrusters.true_health))
            log.estimated_health.append(list(step_out.health_belief.mean))
            log.p05_health.append(list(step_out.health_belief.percentile_05))
            log.p95_health.append(list(step_out.health_belief.percentile_95))
            log.belief_entropy.append(step_out.health_belief.entropy)
            
            local_cur = world.currents.get_current(world.state.x, world.state.y)
            log.true_current.append([float(local_cur[0]), float(local_cur[1])])
            est_cur = planner.dist_est.current_estimate
            log.est_current.append([float(est_cur[0]), float(est_cur[1])])
            
            _, _, clearance = world.obstacles.check_collision(world.state.x, world.state.y, world.dynamics.radius, current_time=t)
            log.min_clearances.append(clearance)
            log.d_safe_history.append(step_out.current_d_safe)
            log.a_evade_history.append(step_out.limits.a_evade)
            
            log.cert_valid.append(step_out.certificate_result.is_valid)
            log.cert_margin_wh.append(step_out.certificate_result.energy_margin_wh)
            log.cert_reason.append(step_out.certificate_result.reason)
            log.cert_latest_return_path = step_out.certificate_result.return_path
            
            log.planner_modes.append(step_out.current_mode.value)
            lat = step_out.planned_trajectory.solve_time_sec if step_out.planned_trajectory else 0.0
            log.solver_latencies.append(lat)
            
            if step_out.is_event_replan:
                log.replan_events.append({
                    "timestamp": t,
                    "reason": step_out.replan_reason,
                    "mode": step_out.current_mode.value,
                })
                
            log.commanded_u.append(list(u_cmd))
            log.power_watts.append(world.battery.last_power)
            log.remaining_energy.append(world.battery.remaining_energy)
            log.reserve_energy.append(world.battery.reserve_energy)
            log.energy_consumed.append(world.battery.energy_consumed)
            log.battery_soc.append(world.battery.state_of_charge)
            
            # Record dynamic obstacle ground-truth positions
            obs_pos_dict = {o.id: [float(o.x), float(o.y)] for o in world.obstacles.dynamic_obstacles}
            log.obstacles_positions.append(obs_pos_dict)

            # Check termination criteria (e.g. docked, collision, or battery dead)
            dist_to_dock = np.hypot(world.state.x - cfg.dock_x, world.state.y - cfg.dock_y)
            if step_out.current_mode.value == "RETURN" and dist_to_dock < cfg.dock_radius and t > 5.0:
                # Successfully docked!
                break
            if world.battery.state_of_charge <= 0.01:
                # Battery depleted
                break

        log.world_collision_flag = world.collision_occurred
        log.waypoints_reached = planner.current_wp_idx
        log.metrics = compute_metrics_from_log(log)

        if save_result:
            os.makedirs(results_dir, exist_ok=True)
            slug = re.sub(r"_+", "_", re.sub(r"[^a-z0-9-]+", "_", scenario_name.lower())).strip("_")
            save_name = f"{slug}_{method}_seed{cfg.seed}.npz"
            save_path = os.path.join(results_dir, save_name)
            np.savez_compressed(
                save_path,
                times=np.array(log.times),
                auv_x=np.array(log.auv_x),
                auv_y=np.array(log.auv_y),
                auv_psi=np.array(log.auv_psi),
                true_health=np.array(log.true_health),
                est_health=np.array(log.estimated_health),
                min_clearances=np.array(log.min_clearances),
                d_safe=np.array(log.d_safe_history),
                modes=np.array(log.planner_modes),
                battery_soc=np.array(log.battery_soc),
                energy_margin_wh=np.array(log.cert_margin_wh),
            )

        return log
