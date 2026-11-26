"""Regression tests for Resident AUV Scenario S1 debugging and validation.

Verifies:
1. Healthy, unobstructed AUV can complete a feasible mission and return to the dock.
2. Return certificate rejects an energy-infeasible mission.
3. Docking success requires the vehicle to actually enter the specified docking region and satisfy documented conditions.
4. The baseline and proposed planners use distinct control logic.
5. Energy units and energy margins are internally consistent.
6. Simulation termination cannot silently turn an unfinished mission into a successful one.
7. The reported metrics are derived from real simulation logs.
"""

import os
import numpy as np
import pytest
from types import SimpleNamespace

from resident_auv.sim.world import SimulationConfig, SubseaWorld
from resident_auv.sim.battery import BatterySystem, BatteryConfig
from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.planning.certificate import ReturnFeasibilityCertificate
from resident_auv.experiments.run_scenario import ScenarioRunner
from resident_auv.experiments.metrics import compute_metrics_from_log, ExperimentMetrics
from resident_auv.experiments.baselines import get_planner_for_method


def test_healthy_unobstructed_auv_completes_mission_and_returns():
    """Verify that a healthy, unobstructed AUV completes a feasible waypoint mission and docks successfully."""
    sim_config = SimulationConfig(
        total_time=45.0,
        dt=0.1,
        seed=42,
        init_x=1.0,
        init_y=1.0,
        init_psi=0.0,
        dock_x=0.0,
        dock_y=0.0,
        dock_radius=1.5,
        waypoints=[(6.0, 3.0)],
        structures=[],
        pipeline_points=[],
        fault_type="none",
    )

    scenario_dict = {
        "name": "healthy_unobstructed_test",
        "description": "Short feasible mission without obstacles or faults",
        "battery": {
            "capacity_wh": 50.0,
            "reserve_fraction": 0.20,
        },
        "current": {
            "v_base_x": 0.05,
            "v_base_y": 0.0,
        },
    }

    log = ScenarioRunner.run(
        scenario_yaml_path=None,
        scenario_dict=scenario_dict,
        sim_config=sim_config,
        method="proposed",
    )

    assert log.metrics is not None
    # 1. Docking success must be achieved
    assert log.metrics.dock_return_success is True, "AUV failed to complete mission and dock!"
    # 2. No collisions
    assert log.metrics.collision_occurred is False
    # 3. Final position within dock radius
    final_x = log.auv_x[-1]
    final_y = log.auv_y[-1]
    dist_to_dock = np.hypot(final_x - sim_config.dock_x, final_y - sim_config.dock_y)
    assert dist_to_dock <= sim_config.dock_radius, f"AUV ended at {dist_to_dock:.2f}m from dock, outside {sim_config.dock_radius}m!"
    # 4. Energy margin at dock must be positive
    assert log.metrics.energy_margin_at_dock_wh > 0.0


def test_certificate_rejects_energy_infeasible_mission():
    """Verify return certificate rejects candidate states when remaining battery cannot cover return plus reserve."""
    cert = ReturnFeasibilityCertificate(grid_resolution=1.0)
    limits = DirectionalLimits(
        a_surge_max=0.8,
        a_surge_min=-0.8,
        a_sway_max=0.5,
        a_yaw_max=1.0,
        a_evade=0.4,
        v_cruise_max=0.8,
    )

    # Candidate position far away from dock (50.0, 30.0), distance ~58.3 m
    # Return path requires several thousand Joules
    # Setting remaining_energy_j barely 100 J above reserve_energy_j
    res = cert.check_certificate(
        terminal_pos=(50.0, 30.0),
        terminal_time=20.0,
        dock_pos=(0.0, 0.0),
        remaining_energy_j=20100.0,
        reserve_energy_j=20000.0,  # Available margin is only 100 J
        belief=None,
        limits=limits,
        obstacle_tubes=[],
        static_structures=[],
        estimated_current=np.array([0.05, 0.0]),
    )

    assert not res.is_valid, "Certificate should have rejected energy-infeasible candidate state!"
    assert res.reason == "insufficient_energy"
    assert res.energy_margin_joules < 0.0


def test_docking_success_requires_dock_entry_and_valid_conditions():
    """Verify docking success strictly requires entering the dock radius, no collision, returning state, and battery."""
    cfg = SimulationConfig(dock_x=0.0, dock_y=0.0, dock_radius=1.5, waypoints=[(10.0, 5.0)])

    # Helper to construct minimal log for metrics evaluation
    def make_mock_log(final_x, final_y, col_flag, min_clear, was_returning, final_soc):
        log = SimpleNamespace()
        log.scenario_name = "test"
        log.method_name = "test_method"
        log.config = cfg
        log.times = [0.0, 1.0]
        log.min_clearances = [min_clear, min_clear]
        log.world_collision_flag = col_flag
        log.auv_x = [0.0, final_x]
        log.auv_y = [0.0, final_y]
        log.planner_modes = ["RETURN"] if was_returning else ["MISSION"]
        log.waypoints_reached = len(cfg.waypoints) if was_returning else 0
        log.battery_soc = [1.0, final_soc]
        log.energy_consumed = [0.0, 3600.0]
        log.remaining_energy = [100000.0, 96400.0]
        log.reserve_energy = [20000.0, 20000.0]
        log.true_health = [[1.0]*4, [1.0]*4]
        log.estimated_health = [[1.0]*4, [1.0]*4]
        log.cert_valid = [True, True]
        log.solver_latencies = [0.01, 0.01]
        log.belief_entropy = [0.0, 0.0]
        return log

    # Case A: Vehicle stops at d = 2.5m (outside dock_radius 1.5m) -> FAIL
    log_a = make_mock_log(2.5, 0.0, False, 2.0, True, 0.5)
    metrics_a = compute_metrics_from_log(log_a)
    assert metrics_a.dock_return_success is False, "Docking must fail when outside dock radius!"

    # Case B: Vehicle at (0.2, 0.2) within dock radius, but collision occurred -> FAIL
    log_b = make_mock_log(0.2, 0.2, True, -0.1, True, 0.5)
    metrics_b = compute_metrics_from_log(log_b)
    assert metrics_b.dock_return_success is False, "Docking must fail if collision occurred!"

    # Case C: Vehicle at (0.2, 0.2) within dock radius, but battery depleted (soc <= 0.05) -> FAIL
    log_c = make_mock_log(0.2, 0.2, False, 2.0, True, 0.02)
    metrics_c = compute_metrics_from_log(log_c)
    assert metrics_c.dock_return_success is False, "Docking must fail if battery is depleted!"

    # Case D: Vehicle at (0.0, 0.0) at startup but never was returning or completed waypoints -> FAIL
    log_d = make_mock_log(0.0, 0.0, False, 2.0, False, 0.9)
    metrics_d = compute_metrics_from_log(log_d)
    assert metrics_d.dock_return_success is False, "Docking must fail if vehicle never returned or completed mission!"

    # Case E: Vehicle at (0.5, 0.5) within dock radius, returned safely, no collision, ample battery -> SUCCESS
    log_e = make_mock_log(0.5, 0.5, False, 2.0, True, 0.5)
    metrics_e = compute_metrics_from_log(log_e)
    assert metrics_e.dock_return_success is True, "Valid docking should succeed!"


def test_baseline_and_proposed_use_distinct_logic():
    """Verify that baseline and proposed planners instantiate distinct configurations and exhibit different behavior."""
    planner_baseline = get_planner_for_method("conventional")
    planner_proposed = get_planner_for_method("proposed")
    cfg_baseline = planner_baseline.config
    cfg_proposed = planner_proposed.config

    # 1. Structural configuration differences
    assert cfg_baseline.enable_return_certificate is False, "Baseline must NOT enable return certificate!"
    assert cfg_proposed.enable_return_certificate is True, "Proposed method MUST enable return certificate!"

    assert cfg_baseline.enable_health_aware_mpc is False, "Baseline MPC must NOT be health-aware!"
    assert cfg_proposed.enable_health_aware_mpc is True, "Proposed MPC MUST be health-aware!"

    assert cfg_baseline.enable_active_probing is False, "Baseline must NOT enable active probing!"

    # 2. Safety margin adaptation difference in simulation
    yaml_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "resident_auv",
        "experiments",
        "scenarios",
        "s1_thruster_failure.yaml",
    )
    raw_data, sim_cfg = ScenarioRunner.load_scenario_yaml(yaml_path)
    sim_cfg.total_time = 30.0  # Run through fault time at 25s

    log_prop = ScenarioRunner.run(None, raw_data, sim_cfg, method="proposed")
    log_base = ScenarioRunner.run(None, raw_data, sim_cfg, method="b4_fixed_margin")

    # Baseline safety margin must remain perfectly constant
    d_safe_base = np.array(log_base.d_safe_history)
    assert np.all(d_safe_base == d_safe_base[0]), "Baseline d_safe must remain strictly fixed!"

    # Proposed safety margin must dynamically adapt
    d_safe_prop = np.array(log_prop.d_safe_history)
    assert np.max(d_safe_prop) > np.min(d_safe_prop), "Proposed d_safe must dynamically vary with health & relative speed!"


def test_energy_units_and_margin_consistency():
    """Verify that energy units (Wh to Joules), power integration, and reported margins are internally consistent."""
    # 50.0 Wh == 180,000 Joules
    b_cfg = BatteryConfig(capacity_wh=50.0, reserve_fraction=0.20, p_hotel=20.0, k_thrust=1.0)
    battery = BatterySystem(b_cfg)

    assert np.isclose(battery.capacity_joules, 180000.0), "Capacity Joules calculation mismatch!"
    assert np.isclose(battery.reserve_joules, 36000.0), "Reserve Joules calculation mismatch!"

    # Reconfigure capacity and reset
    b_cfg.capacity_wh = 100.0
    battery.reset()
    assert np.isclose(battery.capacity_joules, 360000.0), "Reset failed to update capacity Joules!"
    assert np.isclose(battery.reserve_joules, 72000.0), "Reset failed to update reserve Joules!"

    # Step at 50 W power for 10 s -> 500 Joules consumed
    u = np.zeros(4)  # Draws only hotel power = 20 W
    p, d_e = battery.step(u, dt=10.0)
    assert np.isclose(p, 20.0)
    assert np.isclose(d_e, 200.0)
    assert np.isclose(battery.energy_consumed, 200.0)

    # Conversion to Wh
    consumed_wh = battery.energy_consumed / 3600.0
    assert np.isclose(consumed_wh, 200.0 / 3600.0)

    # Docking energy margin formula consistency: margin = remaining - reserve
    margin_joules = battery.remaining_energy - battery.reserve_joules
    margin_wh = margin_joules / 3600.0
    assert np.isclose(margin_wh, (360000.0 - 200.0 - 72000.0) / 3600.0)


def test_simulation_termination_does_not_mask_unfinished_mission():
    """Verify that premature termination of an incomplete mission truthfully reports failure rather than false success."""
    yaml_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "resident_auv",
        "experiments",
        "scenarios",
        "s1_thruster_failure.yaml",
    )
    raw_data, sim_cfg = ScenarioRunner.load_scenario_yaml(yaml_path)
    # Cut simulation short before AUV can reach distant waypoints or return
    sim_cfg.total_time = 15.0

    log = ScenarioRunner.run(None, raw_data, sim_cfg, method="proposed")

    assert log.metrics.dock_return_success is False, "Prematurely terminated run should not report docking success!"
    assert log.metrics.mission_completion_fraction < 1.0, "AUV should not have completed all waypoints in 15 seconds!"


def test_metrics_derived_from_actual_simulation_logs():
    """Verify that reported metrics are calculated mathematically from real trajectory, obstacle, and health arrays."""
    yaml_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "resident_auv",
        "experiments",
        "scenarios",
        "s1_thruster_failure.yaml",
    )
    raw_data, sim_cfg = ScenarioRunner.load_scenario_yaml(yaml_path)
    sim_cfg.total_time = 25.0

    log = ScenarioRunner.run(None, raw_data, sim_cfg, method="proposed")
    metrics = log.metrics

    # 1. Minimum clearance computation
    expected_min_clear = float(np.min(log.min_clearances))
    assert np.isclose(metrics.min_clearance_m, expected_min_clear, atol=1e-3), (
        f"Metrics clearance {metrics.min_clearance_m} differs from log min {expected_min_clear}!"
    )

    # 2. Health RMSE computation
    true_th = np.array(log.true_health)
    est_th = np.array(log.estimated_health)
    expected_rmse = float(np.sqrt(np.mean((true_th - est_th) ** 2)))
    assert np.isclose(metrics.thruster_health_rmse, expected_rmse, atol=1e-4), (
        f"Metrics RMSE {metrics.thruster_health_rmse} differs from direct array RMSE {expected_rmse}!"
    )

    # 3. Energy consumed computation
    expected_energy_wh = float(log.energy_consumed[-1] / 3600.0)
    assert np.isclose(metrics.total_energy_used_wh, expected_energy_wh, atol=1e-2), (
        f"Metrics energy {metrics.total_energy_used_wh} differs from log energy {expected_energy_wh}!"
    )
