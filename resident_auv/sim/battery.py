"""Battery and nonlinear actuator power model for resident AUV."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class BatteryConfig:
    """Parameters for onboard energy storage and consumption."""
    capacity_wh: float = 120.0        # Total battery capacity in Watt-hours
    initial_soc: float = 1.0          # Initial state-of-charge [0, 1]
    reserve_fraction: float = 0.20    # Mandatory safety reserve (e.g. 20%)
    p_hotel: float = 25.0             # Constant hotel electrical load (Watts)
    k_thrust: float = 0.85            # Power coefficient: P_thruster = k * |u|^1.5


class BatterySystem:
    """Tracks battery state of charge, instantaneous power, and energy consumption."""

    def __init__(self, config: BatteryConfig | None = None):
        self.config = config or BatteryConfig()
        
        # Energy in Joules (1 Wh = 3600 J)
        self.capacity_joules = self.config.capacity_wh * 3600.0
        self.current_energy = self.capacity_joules * np.clip(self.config.initial_soc, 0.0, 1.0)
        self.reserve_joules = self.capacity_joules * self.config.reserve_fraction
        
        self.energy_consumed = 0.0
        self.last_power = self.config.p_hotel

        # Optional degradation state (live fault injection; inactive by default)
        self.loss_multiplier = 1.0          # >1: internal-resistance losses raise energy drawn per Joule delivered
        self.degradation_active = False
        self.energy_lost_to_degradation = 0.0

    @property
    def remaining_energy(self) -> float:
        """Remaining energy in Joules."""
        return max(0.0, self.current_energy)

    @property
    def remaining_energy_wh(self) -> float:
        """Remaining energy in Watt-hours."""
        return self.remaining_energy / 3600.0

    @property
    def reserve_energy(self) -> float:
        """Mandatory reserve threshold in Joules."""
        return self.reserve_joules

    @property
    def reserve_energy_wh(self) -> float:
        """Mandatory reserve threshold in Watt-hours."""
        return self.reserve_joules / 3600.0

    @property
    def state_of_charge(self) -> float:
        """Fractional State of Charge (SoC) in [0, 1]."""
        return float(np.clip(self.current_energy / self.capacity_joules, 0.0, 1.0))

    def compute_power(self, u_cmd: np.ndarray) -> float:
        """Calculate total instantaneous electrical power in Watts.

        P_total = P_hotel + sum_i( k_thrust * |u_i|^1.5 )
        """
        p_actuators = float(np.sum(self.config.k_thrust * (np.abs(u_cmd) ** 1.5)))
        return self.config.p_hotel + p_actuators

    def step(self, u_cmd: np.ndarray, dt: float) -> tuple[float, float]:
        """Integrate power over timestep dt, reducing remaining energy.

        Returns (instantaneous_power_W, energy_used_this_step_J).
        """
        power = self.compute_power(u_cmd) * self.loss_multiplier
        delta_e = power * dt
        
        self.current_energy = max(0.0, self.current_energy - delta_e)
        self.energy_consumed += delta_e
        self.last_power = power
        
        return power, delta_e

    def reset(self) -> None:
        """Reset battery state to configured initial values."""
        self.capacity_joules = self.config.capacity_wh * 3600.0
        self.reserve_joules = self.capacity_joules * self.config.reserve_fraction
        self.current_energy = self.capacity_joules * np.clip(self.config.initial_soc, 0.0, 1.0)
        self.energy_consumed = 0.0
        self.last_power = self.config.p_hotel
        self.loss_multiplier = 1.0
        self.degradation_active = False
        self.energy_lost_to_degradation = 0.0

    def apply_degradation(self, charge_loss_fraction: float, loss_multiplier: float) -> float:
        """Battery degradation (simulator-side fault): a fraction of the *stored* charge is lost
        (failed cell string) and subsequent draw is multiplied by ``loss_multiplier``
        (raised internal resistance). Returns the Joules lost immediately."""
        lost = self.current_energy * float(np.clip(charge_loss_fraction, 0.0, 0.95))
        self.current_energy = max(0.0, self.current_energy - lost)
        self.energy_lost_to_degradation += lost
        self.loss_multiplier = max(1.0, float(loss_multiplier))
        self.degradation_active = True
        return lost

    def clear_degradation(self) -> None:
        """Stop the elevated losses. Charge already lost is not recovered."""
        self.loss_multiplier = 1.0
        self.degradation_active = False
