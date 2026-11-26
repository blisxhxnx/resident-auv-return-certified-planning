"""Tests for capability envelope, wrench polytope, and monotonicity."""

import numpy as np
import pytest
from resident_auv.capability.wrench_set import compute_wrench_polytope
from resident_auv.capability.envelope import CapabilityEnvelope
from resident_auv.sim.thrusters import ThrusterSystem


def test_wrench_polytope_monotonicity():
    """Verify that degrading thrusters strictly contracts the achievable wrench set."""
    sys = ThrusterSystem()
    B = sys.allocation_matrix
    
    th_healthy = np.ones(4)
    poly_healthy = compute_wrench_polytope(B, th_healthy, u_max=35.0)
    
    # Degrade thruster 3 to 50%
    th_degraded_3 = np.array([1.0, 1.0, 0.5, 1.0])
    poly_degraded_3 = compute_wrench_polytope(B, th_degraded_3, u_max=35.0)
    
    # Degrade both thruster 3 and thruster 4
    th_degraded_34 = np.array([1.0, 1.0, 0.3, 0.3])
    poly_degraded_34 = compute_wrench_polytope(B, th_degraded_34, u_max=35.0)
    
    assert poly_degraded_3.area_planar <= poly_healthy.area_planar, "Degraded wrench set must have smaller area!"
    assert poly_degraded_34.area_planar <= poly_degraded_3.area_planar, "Further degradation must further shrink wrench set!"


def test_capability_envelope_limits():
    """Verify acceleration envelope computations for healthy vs degraded states."""
    env = CapabilityEnvelope()
    
    poly_h, limits_h, hull_h = env.compute_envelope(deterministic_theta=np.ones(4))
    poly_d, limits_d, hull_d = env.compute_envelope(deterministic_theta=np.array([1.0, 1.0, 0.4, 1.0]))
    
    assert limits_h.a_surge_max > 0.0
    assert limits_h.a_sway_max > 0.0
    assert limits_h.a_evade > 0.0
    
    # Degraded vehicle has reduced or equal evasion authority
    assert limits_d.a_evade <= limits_h.a_evade + 1e-6, "Degraded evasion acceleration must not exceed healthy!"
    assert len(hull_h) >= 3, "Convex hull of accelerations must form a valid polygon!"
    assert len(hull_d) >= 3, "Degraded hull must form a valid polygon!"
