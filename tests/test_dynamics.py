"""Tests for AUV dynamics, thruster allocation, and environmental currents."""

import numpy as np
import pytest
from resident_auv.sim.dynamics import AUV3DOFDynamics, AUVState, _wrap_angle
from resident_auv.sim.thrusters import ThrusterSystem, ThrusterConfig
from resident_auv.sim.currents import CurrentField, CurrentConfig
from resident_auv.sim.world import SubseaWorld, SimulationConfig


def test_dynamics_numerical_stability():
    """Verify that dynamics integration remains finite and stable over 500 steps."""
    dyn = AUV3DOFDynamics()
    state = AUVState(x=0.0, y=0.0, psi=0.0, u=0.5, v=0.0, r=0.1)
    tau = np.array([10.0, 2.0, 0.5])
    current = np.array([0.2, -0.1])
    dt = 0.05
    
    for _ in range(500):
        state = dyn.step_rk4(state, tau, current, dt)
        assert np.all(np.isfinite(state.to_array())), "State contained NaN or Inf!"
        assert np.all(np.isfinite(state.acceleration())), "Acceleration contained NaN or Inf!"
        assert -np.pi <= state.psi <= np.pi, "Heading angle was not properly wrapped!"


def test_thruster_allocation_and_wrench():
    """Verify thruster allocation matrix B maps commands to expected wrench."""
    sys = ThrusterSystem()
    B = sys.allocation_matrix
    assert B.shape == (3, 4), "Thruster allocation matrix must be 3x4!"
    
    # Symmetrical forward thrust (all thrusters pushing forward symmetrically)
    # T1 (+45 deg), T2 (-45 deg), T3 (+135 deg), T4 (-135 deg)
    # u = [10, 10, -10, -10] gives pure positive surge
    u_fwd = np.array([10.0, 10.0, -10.0, -10.0])
    wrench = sys.compute_nominal_wrench(u_fwd)
    
    # Surge should be strongly positive, sway and yaw moment should be near zero
    assert wrench[0] > 0.0, "Forward thruster command should produce positive surge!"
    assert abs(wrench[1]) < 1e-10, "Symmetric command should produce zero net sway!"
    assert abs(wrench[2]) < 1e-10, "Symmetric command should produce zero net yaw moment!"


def test_fault_injection_modifies_only_ground_truth():
    """Verify that fault injection updates only simulator ground truth."""
    sim_cfg = SimulationConfig(
        fault_type="abrupt",
        fault_time=1.0,
        fault_thruster=2, # Thruster 3
        fault_severity=0.5,
        dt=0.1,
    )
    world = SubseaWorld(sim_cfg)
    
    # Before fault time (t < 1.0)
    for _ in range(5):
        world.step(np.zeros(4))
    assert np.allclose(world.thrusters.true_health, [1.0, 1.0, 1.0, 1.0])
    
    # Step past fault time (t >= 1.0)
    for _ in range(10):
        world.step(np.zeros(4))
        
    assert world.thrusters.true_health[2] == 0.5, "Thruster 3 health should be 0.5 after fault!"
    assert world.thrusters.true_health[0] == 1.0, "Thruster 1 health should remain 1.0!"


def test_angle_wrapping():
    """Verify angle wrap utility correctly keeps angles in [-pi, pi]."""
    assert np.isclose(_wrap_angle(3.0 * np.pi), np.pi) or np.isclose(_wrap_angle(3.0 * np.pi), -np.pi)
    assert np.isclose(_wrap_angle(-3.0 * np.pi), -np.pi) or np.isclose(_wrap_angle(-3.0 * np.pi), np.pi)
    assert np.isclose(_wrap_angle(0.5), 0.5)
    assert np.isclose(_wrap_angle(2.0 * np.pi + 0.2), 0.2)


def test_ocean_current_and_wake():
    """Verify current field generation, stochastic gusts, and wake attenuation."""
    cf = CurrentField(CurrentConfig(v_base_x=0.3, v_base_y=0.0, gust_sigma=0.05, seed=123))
    cf.add_wake_structure(10.0, 0.0, radius=2.0)
    
    # Far upstream (x = 5.0, y = 0.0) -> full current
    v_up = cf.get_current(5.0, 0.0)
    # Directly downstream in wake (x = 13.0, y = 0.0) -> reduced speed
    v_wake = cf.get_current(13.0, 0.0)
    
    assert v_wake[0] < v_up[0], "Current speed in structure wake must be attenuated!"
