"""Tests for particle-filter thruster-health estimation."""

import numpy as np
import pytest
from resident_auv.health.particle_filter import HealthParticleFilter, ParticleFilterConfig
from resident_auv.sim.dynamics import AUV3DOFDynamics, AUVState
from resident_auv.sim.thrusters import ThrusterSystem
from resident_auv.sim.sensors import SensorObservations


def test_particle_filter_initialization_and_weights():
    """Verify particle filter initializes correctly with valid weights."""
    pf = HealthParticleFilter(config=ParticleFilterConfig(num_particles=150))
    belief = pf.current_belief
    
    assert belief.mean.shape == (4,)
    assert np.all(belief.mean >= 0.0) and np.all(belief.mean <= 1.0)
    assert np.isclose(np.sum(pf.weights), 1.0)
    assert np.all(pf.weights >= 0.0)
    assert belief.covariance.shape == (4, 4)
    assert np.all(belief.percentile_05 <= belief.percentile_95)


def test_estimator_no_access_to_hidden_health():
    """Verify strict information separation: pf has no attribute or parameter pointing to true health."""
    pf = HealthParticleFilter()
    assert not hasattr(pf, "_theta_true")
    assert not hasattr(pf, "true_health")
    assert not hasattr(pf, "fault_state")


def test_health_estimation_responds_to_injected_fault():
    """Verify that simulated degradation in thruster 3 produces a matching drop in estimated health."""
    dyn = AUV3DOFDynamics()
    thrusters = ThrusterSystem()
    pf = HealthParticleFilter(dynamics=dyn, thrusters=thrusters, config=ParticleFilterConfig(num_particles=300, seed=42))
    
    # Simulate a thruster 3 fault: true health theta_3 = 0.5
    thrusters.set_true_health([1.0, 1.0, 0.5, 1.0])
    
    # Apply excitation maneuvers that use thruster 3
    # Command forward surge and yaw so all thrusters are active
    state = AUVState()
    current_est = np.zeros(2)
    dt = 0.1
    
    for step in range(60):
        # Oscillating excitation command
        t = step * dt
        u_cmd = np.array([
            15.0 + 5.0 * np.sin(t),
            15.0 - 5.0 * np.sin(t),
            -15.0 + 8.0 * np.cos(t),
            -15.0 - 8.0 * np.cos(t),
        ])
        
        # Physical world simulation
        tau_actual = thrusters.compute_actual_wrench(u_cmd)
        state = dyn.step_rk4(state, tau_actual, np.zeros(2), dt)
        
        # Sensor reading with slight noise
        obs = SensorObservations(
            timestamp=t,
            measured_pose=state.pose(),
            measured_vel=state.velocity(),
            measured_accel=state.acceleration() + np.random.normal(0, 0.02, 3),
            commanded_u=u_cmd,
        )
        
        # Estimator update
        belief = pf.update(obs, current_est, dt)

    # Thruster 3 estimated health must have dropped markedly below healthy (1.0)
    assert belief.mean[2] < 0.75, f"Thruster 3 estimate {belief.mean[2]} failed to detect 0.5 degradation!"
    # Healthy thrusters should remain higher than thruster 3
    assert belief.mean[0] > belief.mean[2], "Healthy thruster 1 should have higher health estimate than thruster 3!"
