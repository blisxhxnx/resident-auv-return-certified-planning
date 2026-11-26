"""Tests for obstacle tracking, prediction uncertainty tubes, and adaptive safety margins."""

import numpy as np
import pytest
from resident_auv.perception.tracker import ObstacleKalmanTracker
from resident_auv.perception.prediction import ObstaclePredictor
from resident_auv.planning.d_safe import AdaptiveSafetyDistance
from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.sim.sensors import ObstacleDetection


def test_obstacle_kalman_tracker_convergence():
    """Verify constant-velocity Kalman filter tracks a crossing obstacle."""
    tracker = ObstacleKalmanTracker(process_accel_std=0.1)
    
    # Simulate an obstacle moving from (10, 0) with velocity (0.0, 0.5)
    true_x, true_y = 10.0, 0.0
    true_vx, true_vy = 0.0, 0.5
    dt = 0.2
    
    for k in range(25):
        t = k * dt
        meas_x = true_x + np.random.normal(0, 0.03)
        meas_y = true_y + np.random.normal(0, 0.03)
        det = ObstacleDetection(
            obstacle_id="rov_1",
            measured_x=meas_x,
            measured_y=meas_y,
            range_m=10.0,
            bearing_rad=0.0,
            radius=1.5,
            timestamp=t,
            covariance=np.diag([0.01, 0.01]),
        )
        tracks = tracker.update([det], current_time=t, dt=dt)
        
        # Advance true position
        true_x += true_vx * dt
        true_y += true_vy * dt

    assert len(tracks) == 1
    trk = tracks[0]
    assert np.isclose(trk.position[0], true_x, atol=0.5)
    assert np.isclose(trk.position[1], true_y, atol=0.5)
    assert np.isclose(trk.velocity[1], true_vy, atol=0.25)


def test_prediction_tube_growth():
    """Verify that future prediction covariance and uncertainty tube radius grow monotonically."""
    tracker = ObstacleKalmanTracker()
    det = ObstacleDetection(
        obstacle_id="rov_1",
        measured_x=15.0,
        measured_y=5.0,
        range_m=10.0,
        bearing_rad=0.0,
        radius=1.5,
        timestamp=0.0,
        covariance=np.diag([0.05, 0.05]),
    )
    tracks = tracker.update([det], current_time=0.0, dt=0.1)
    
    predictor = ObstaclePredictor(process_accel_std=0.2, confidence_sigma=2.0)
    tube = predictor.predict_obstacle_tube(tracks[0], horizon_steps=10, dt=0.5, start_time=0.0)
    
    assert len(tube.positions) == 10
    assert len(tube.tube_radii) == 10
    
    # Tube radius should grow over time as uncertainty accumulates
    for i in range(len(tube.tube_radii) - 1):
        assert tube.tube_radii[i + 1] >= tube.tube_radii[i], "Uncertainty tube radius must grow over future horizon!"


def test_adaptive_safety_distance_scales_with_health_and_speed():
    """Verify that d_safe increases when evasion acceleration decreases or relative speed increases."""
    safety_calc = AdaptiveSafetyDistance()
    
    limits_healthy = DirectionalLimits(
        a_surge_max=0.8,
        a_surge_min=-0.8,
        a_sway_max=0.5,
        a_yaw_max=1.0,
        a_evade=0.45,
        v_cruise_max=0.8,
    )
    
    limits_degraded = DirectionalLimits(
        a_surge_max=0.4,
        a_surge_min=-0.4,
        a_sway_max=0.2,
        a_yaw_max=0.4,
        a_evade=0.15,  # Much lower evasion capability
        v_cruise_max=0.5,
    )
    
    v_rel = 1.0  # 1.0 m/s closing speed
    d_healthy = safety_calc.compute_d_safe(limits_healthy, v_rel=v_rel)
    d_degraded = safety_calc.compute_d_safe(limits_degraded, v_rel=v_rel)
    d_fixed = safety_calc.compute_fixed_baseline_margin()
    
    # Degraded vehicle must maintain larger safety margin than healthy vehicle
    assert d_degraded > d_healthy, "Degraded vehicle must keep a larger safety distance!"
    
    # Higher relative speed increases required clearance
    d_fast = safety_calc.compute_d_safe(limits_healthy, v_rel=2.0)
    assert d_fast > d_healthy, "Higher relative closing velocity must increase safety distance!"
