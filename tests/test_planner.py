"""Tests for local MPC replanner, mode manager, and master planner."""

import numpy as np
import pytest
from resident_auv.planning.mpc import LocalMPCPlanner, MPCConfig
from resident_auv.planning.mode_manager import ModeManager, PlannerMode
from resident_auv.planning.planner import ResidentAUVPlanner, PlannerConfig
from resident_auv.planning.certificate import ReturnCertificateResult
from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.sim.dynamics import AUVState
from resident_auv.sim.sensors import SensorObservations


def test_mpc_solver_basic():
    """Verify MPC solves without exception and outputs bounded control commands."""
    mpc = LocalMPCPlanner()
    state = AUVState(x=0.0, y=0.0, psi=0.0, u=0.2, v=0.0, r=0.0)
    target = (10.0, 5.0)
    limits = DirectionalLimits(0.8, -0.8, 0.5, 1.0, 0.4, 0.8)
    
    sol = mpc.solve(
        current_state=state,
        target_pos=target,
        belief=None,
        limits=limits,
        d_safe=2.5,
        obstacle_tubes=[],
        estimated_current=np.zeros(2),
        current_time=0.0,
    )
    
    assert sol.success
    assert sol.commanded_u.shape == (4,)
    assert np.all(np.abs(sol.commanded_u) <= 35.0)
    assert len(sol.planned_positions) == mpc.N + 1


def test_mode_manager_transitions():
    """Verify finite-state mode manager follows safety priorities."""
    mgr = ModeManager(obstacle_interaction_dist=10.0)
    
    # Healthy, clear path -> MISSION
    cert_valid = ReturnCertificateResult(is_valid=True, reason="certified", energy_margin_joules=50000.0)
    mode1 = mgr.evaluate_mode(
        current_time=0.0, dt=0.1, min_obstacle_dist=20.0,
        cert_result=cert_valid, belief=None, is_probing=False,
        mission_completed=False, severe_fault_detected=False,
    )
    assert mode1 == PlannerMode.MISSION
    
    # Obstacle moves close (< 10 m) -> AVOID
    mode2 = mgr.evaluate_mode(
        current_time=1.0, dt=0.1, min_obstacle_dist=6.0,
        cert_result=cert_valid, belief=None, is_probing=False,
        mission_completed=False, severe_fault_detected=False,
    )
    assert mode2 == PlannerMode.AVOID
    
    # Blocked dock -> HOLD
    cert_blocked = ReturnCertificateResult(is_valid=False, reason="dock_path_blocked", energy_margin_joules=50000.0)
    mode3 = mgr.evaluate_mode(
        current_time=2.0, dt=0.1, min_obstacle_dist=15.0,
        cert_result=cert_blocked, belief=None, is_probing=False,
        mission_completed=False, severe_fault_detected=False,
    )
    assert mode3 == PlannerMode.HOLD
    
    # Severe fault -> RETURN
    mode4 = mgr.evaluate_mode(
        current_time=3.0, dt=0.1, min_obstacle_dist=15.0,
        cert_result=cert_valid, belief=None, is_probing=False,
        mission_completed=False, severe_fault_detected=True,
    )
    assert mode4 == PlannerMode.RETURN


def test_planner_integration_step():
    """Verify ResidentAUVPlanner executes end-to-end step cycle and logs metrics."""
    planner = ResidentAUVPlanner()
    obs = SensorObservations(
        timestamp=0.0,
        measured_pose=np.array([2.0, 2.0, 0.0]),
        measured_vel=np.array([0.1, 0.0, 0.0]),
        measured_accel=np.zeros(3),
        commanded_u=np.zeros(4),
        obstacle_detections=[],
    )
    
    out = planner.step(obs, remaining_energy_j=100000.0, reserve_energy_j=20000.0, dt=0.1)
    
    assert out.commanded_u.shape == (4,)
    assert out.current_mode in PlannerMode
    assert out.current_d_safe > 0.0
    assert out.certificate_result is not None
