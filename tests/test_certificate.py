"""Tests for the return-feasibility certificate."""

import numpy as np
import pytest
from resident_auv.planning.certificate import ReturnFeasibilityCertificate, ReturnCertificateResult
from resident_auv.capability.envelope import DirectionalLimits
from resident_auv.perception.prediction import PredictedTrajectoryTube


def test_certificate_valid_case():
    """Verify certificate succeeds when dock path is clear and battery is ample."""
    cert = ReturnFeasibilityCertificate(grid_resolution=1.0)
    
    limits = DirectionalLimits(
        a_surge_max=0.8,
        a_surge_min=-0.8,
        a_sway_max=0.5,
        a_yaw_max=1.0,
        a_evade=0.4,
        v_cruise_max=0.8,
    )
    
    res = cert.check_certificate(
        terminal_pos=(15.0, 5.0),
        terminal_time=10.0,
        dock_pos=(0.0, 0.0),
        remaining_energy_j=100000.0,  # Ample battery
        reserve_energy_j=20000.0,
        belief=None,
        limits=limits,
        obstacle_tubes=[],
        static_structures=[],
        estimated_current=np.array([0.1, 0.0]),
    )
    
    assert res.is_valid, f"Certificate failed unexpectedly: {res.reason}"
    assert res.reason == "certified"
    assert res.energy_margin_joules > 0.0
    assert len(res.return_path) >= 2
    assert len(res.stated_assumptions) > 0


def test_certificate_rejects_insufficient_energy():
    """Verify certificate rejects candidate states when remaining battery cannot cover return plus reserve."""
    cert = ReturnFeasibilityCertificate(grid_resolution=1.0)
    
    limits = DirectionalLimits(
        a_surge_max=0.8,
        a_surge_min=-0.8,
        a_sway_max=0.5,
        a_yaw_max=1.0,
        a_evade=0.4,
        v_cruise_max=0.8,
    )
    
    # Very low battery: remaining is barely equal to reserve, zero margin for return
    res = cert.check_certificate(
        terminal_pos=(30.0, 10.0),
        terminal_time=20.0,
        dock_pos=(0.0, 0.0),
        remaining_energy_j=20100.0,
        reserve_energy_j=20000.0,     # Only 100 J left, return path requires > 1000 J
        belief=None,
        limits=limits,
        obstacle_tubes=[],
        static_structures=[],
        estimated_current=np.array([0.1, 0.0]),
    )
    
    assert not res.is_valid
    assert res.reason == "insufficient_energy"
    assert res.energy_margin_joules < 0.0


def test_certificate_rejects_blocked_dock():
    """Verify certificate rejects candidate trajectories when dock entrance is completely blocked."""
    cert = ReturnFeasibilityCertificate(grid_resolution=1.0)
    
    limits = DirectionalLimits(
        a_surge_max=0.8,
        a_surge_min=-0.8,
        a_sway_max=0.5,
        a_yaw_max=1.0,
        a_evade=0.4,
        v_cruise_max=0.8,
    )
    
    # Place a massive obstacle tube right in front of the dock (0, 0)
    blocked_tube = PredictedTrajectoryTube(
        obstacle_id="blocking_barge",
        radius_base=12.0,
        timestamps=np.linspace(10.0, 100.0, 20),
        positions=np.zeros((20, 2)), # Centered at dock entrance
        tube_radii=np.full(20, 15.0),
    )
    
    res = cert.check_certificate(
        terminal_pos=(20.0, 0.0),
        terminal_time=10.0,
        dock_pos=(0.0, 0.0),
        remaining_energy_j=100000.0,
        reserve_energy_j=20000.0,
        belief=None,
        limits=limits,
        obstacle_tubes=[blocked_tube],
        static_structures=[],
        estimated_current=np.array([0.0, 0.0]),
    )
    
    assert not res.is_valid
    assert res.reason == "dock_path_blocked"
