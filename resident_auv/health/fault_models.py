"""Fault models and fault injection definitions."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import numpy as np


class FaultType(str, Enum):
    NONE = "none"
    ABRUPT = "abrupt"
    GRADUAL = "gradual"
    AMBIGUOUS = "ambiguous"


@dataclass
class FaultScenario:
    """Description of an actuator degradation event."""
    fault_type: FaultType = FaultType.NONE
    onset_time: float = 30.0            # Time when degradation begins (s)
    primary_thruster: int = 2           # 0-indexed (Thruster 3 is index 2)
    severity: float = 0.5               # Degraded effectiveness (e.g. 0.5 = 50% capacity)
    secondary_thruster: int = 0         # Secondary thruster for ambiguous fault
    fouling_rate: float = 0.015         # Effectiveness loss per second for gradual fouling

    def evaluate_ground_truth(self, current_time: float, num_thrusters: int = 4) -> np.ndarray:
        """Compute true hidden actuator effectiveness vector at time t."""
        theta = np.ones(num_thrusters, dtype=float)
        if self.fault_type == FaultType.NONE or current_time < self.onset_time:
            return theta

        dt_after = current_time - self.onset_time
        if self.fault_type == FaultType.ABRUPT:
            theta[self.primary_thruster] = self.severity
        elif self.fault_type == FaultType.GRADUAL:
            decay = self.fouling_rate * dt_after
            theta[self.primary_thruster] = max(self.severity, 1.0 - decay)
        elif self.fault_type == FaultType.AMBIGUOUS:
            # Symmetrically degrading both or creating an ambiguous signature
            theta[self.primary_thruster] = self.severity
            theta[self.secondary_thruster] = 0.75  # matches SubseaWorld._apply_fault_injection

        return np.clip(theta, 0.0, 1.0)
