"""Tests for nonlinear battery consumption and energy budget."""

import numpy as np
import pytest
from resident_auv.sim.battery import BatterySystem, BatteryConfig
from resident_auv.sim.thrusters import ThrusterSystem


def test_battery_power_calculation():
    """Verify nonlinear actuator power calculation P = P_hotel + sum(k * |u|^1.5)."""
    cfg = BatteryConfig(p_hotel=20.0, k_thrust=1.0)
    battery = BatterySystem(cfg)
    
    # All zero thrusters -> only hotel load
    u_zero = np.zeros(4)
    p_zero = battery.compute_power(u_zero)
    assert np.isclose(p_zero, 20.0), "Zero thrust should draw exactly hotel load!"
    
    # 4 thrusters each at 4.0 N -> 4 * 1.0 * (4.0^1.5) = 4 * 8.0 = 32.0 W + 20.0 W = 52.0 W
    u_test = np.array([4.0, 4.0, 4.0, 4.0])
    p_test = battery.compute_power(u_test)
    assert np.isclose(p_test, 52.0), f"Expected 52.0 W, got {p_test} W!"


def test_energy_depletion_and_step():
    """Verify battery energy decrements properly over time."""
    cfg = BatteryConfig(capacity_wh=10.0, initial_soc=1.0, p_hotel=50.0, k_thrust=0.0)
    battery = BatterySystem(cfg)
    
    init_e = battery.remaining_energy
    assert init_e == 10.0 * 3600.0
    
    # Step 10 seconds at 50 W -> 500 Joules
    p, delta_e = battery.step(np.zeros(4), dt=10.0)
    assert np.isclose(delta_e, 500.0)
    assert np.isclose(battery.remaining_energy, init_e - 500.0)
    assert battery.state_of_charge < 1.0


def test_degraded_thruster_increases_energy_cost():
    """Verify that degraded thrusters demand higher commands and more electrical energy."""
    sys = ThrusterSystem()
    battery = BatterySystem()
    
    desired_wrench = np.array([15.0, 0.0, 0.0])
    
    # Healthy vehicle allocation
    theta_healthy = np.ones(4)
    u_healthy = sys.allocate(desired_wrench, theta_healthy)
    p_healthy = battery.compute_power(u_healthy)
    
    # Degraded vehicle allocation (thrusters 2 and 3 degraded to 50%)
    theta_degraded = np.array([1.0, 1.0, 0.5, 0.5])
    u_degraded = sys.allocate(desired_wrench, theta_degraded)
    p_degraded = battery.compute_power(u_degraded)
    
    # Degraded vehicle requires higher thrust commands to achieve same wrench
    assert p_degraded > p_healthy, "Degraded thrusters must require more electrical power for equivalent force!"
