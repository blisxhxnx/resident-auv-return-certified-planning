"""Safety-gated active health probing for reducing actuator uncertainty."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from resident_auv.health.particle_filter import HealthBelief
from resident_auv.planning.certificate import ReturnCertificateResult


@dataclass
class ProbingConfig:
    """Parameters governing active diagnostic maneuvers."""
    enabled: bool = True
    entropy_threshold: float = -1.5     # Trigger probing if health entropy exceeds this
    min_cert_margin_wh: float = 8.0     # Minimum return certificate slack required (Wh)
    min_obstacle_dist: float = 12.0     # Suppress probing if any obstacle is closer than this (m)
    probe_amplitude: float = 6.0        # Diagnostic thruster command amplitude (N)
    probe_frequency: float = 0.5        # Excitation frequency (Hz)
    max_duration_sec: float = 4.0       # Maximum probing burst duration (s)


class ActiveProbingManager:
    """Coordinates information-seeking excitation maneuvers when safe to do so."""

    def __init__(self, config: ProbingConfig | None = None):
        self.config = config or ProbingConfig()
        self.active_probing: bool = False
        self.probing_timer: float = 0.0
        self.targeted_thruster: int = 0

    def can_probe(
        self,
        belief: HealthBelief,
        cert_result: ReturnCertificateResult,
        min_obstacle_distance: float,
    ) -> bool:
        """Determine if safety criteria permit an active diagnostic maneuver."""
        if not self.config.enabled:
            return False

        # 1. Certificate must be valid with plenty of energy margin slack
        if not cert_result.is_valid:
            return False
        if cert_result.energy_margin_wh < self.config.min_cert_margin_wh:
            return False

        # 2. No dynamic obstacle inside interaction horizon
        if min_obstacle_distance < self.config.min_obstacle_dist:
            return False

        # 3. High diagnostic uncertainty (entropy exceeds threshold or individual variance high)
        variances = np.diag(belief.covariance)
        max_var = float(np.max(variances))
        
        return (belief.entropy > self.config.entropy_threshold) or (max_var > 0.04)

    def step(
        self,
        dt: float,
        belief: HealthBelief,
        cert_result: ReturnCertificateResult,
        min_obstacle_distance: float,
    ) -> tuple[bool, np.ndarray]:
        """Update probing state and return (is_probing_active, delta_u_probing)."""
        safe = self.can_probe(belief, cert_result, min_obstacle_distance)

        if not safe:
            self.active_probing = False
            self.probing_timer = 0.0
            return False, np.zeros(4)

        if not self.active_probing:
            # Start probing burst: target the thruster with highest uncertainty variance
            self.active_probing = True
            self.probing_timer = 0.0
            variances = np.diag(belief.covariance)
            self.targeted_thruster = int(np.argmax(variances))

        self.probing_timer += dt
        if self.probing_timer > self.config.max_duration_sec:
            # Completed burst
            self.active_probing = False
            self.probing_timer = 0.0
            return False, np.zeros(4)

        # Generate small sinusoidal excitation on the targeted actuator
        amp = self.config.probe_amplitude
        freq = self.config.probe_frequency
        val = amp * np.sin(2.0 * np.pi * freq * self.probing_timer)
        
        delta_u = np.zeros(4)
        delta_u[self.targeted_thruster] = val
        return True, delta_u
