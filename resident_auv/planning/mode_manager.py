"""Finite-state mode manager governing vehicle mission lifecycle and safety transitions."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from resident_auv.health.particle_filter import HealthBelief
from resident_auv.planning.certificate import ReturnCertificateResult


class PlannerMode(str, Enum):
    MISSION = "MISSION"     # Tracking inspection waypoints
    AVOID = "AVOID"         # Prioritizing collision evasion
    PROBE = "PROBE"         # Safety-gated diagnostic excitation
    HOLD = "HOLD"           # Waiting / station-keeping near blocked path
    DETOUR = "DETOUR"       # Certified diversion route
    RETURN = "RETURN"       # Returning to docking station


@dataclass
class ModeTransitionEvent:
    """Record of a discrete mode change with timestamp and cause."""
    timestamp: float
    from_mode: PlannerMode
    to_mode: PlannerMode
    reason: str


class ModeManager:
    """Hierarchical finite-state machine enforcing:
    Priority 1: Collision avoidance & safe return
    Priority 2: Energy sufficiency
    Priority 3: Health diagnosis
    Priority 4: Mission progress
    """

    def __init__(
        self,
        obstacle_interaction_dist: float = 12.0,
        return_margin_threshold_wh: float = 2.0, # Return immediately if margin drops below this
        hold_max_duration_sec: float = 15.0,
    ):
        self.obstacle_interaction_dist = obstacle_interaction_dist
        self.return_margin_threshold_wh = return_margin_threshold_wh
        self.hold_max_duration = hold_max_duration_sec
        
        self.current_mode = PlannerMode.MISSION
        self.mode_timer: float = 0.0
        self.history: list[ModeTransitionEvent] = []
        self.returning_to_dock: bool = False

    def reset(self) -> None:
        """Reset state machine for fresh simulation run."""
        self.current_mode = PlannerMode.MISSION
        self.mode_timer = 0.0
        self.history.clear()
        self.returning_to_dock = False

    def evaluate_mode(
        self,
        current_time: float,
        dt: float,
        min_obstacle_dist: float,
        cert_result: ReturnCertificateResult,
        belief: HealthBelief,
        is_probing: bool,
        mission_completed: bool,
        severe_fault_detected: bool,
    ) -> PlannerMode:
        """Evaluate priorities and execute mode transitions."""
        self.mode_timer += dt
        prev_mode = self.current_mode
        next_mode = self.current_mode
        transition_reason = ""

        # Priority 1 & 2: Collision Avoidance and Return Feasibility
        if mission_completed:
            next_mode = PlannerMode.RETURN
            self.returning_to_dock = True
            transition_reason = "Inspection mission completed; returning to dock"
        elif severe_fault_detected:
            next_mode = PlannerMode.RETURN
            self.returning_to_dock = True
            transition_reason = "Severe actuator failure detected; aborting mission to preserve vehicle"
        elif not cert_result.is_valid:
            if cert_result.reason == "dock_path_blocked":
                # Dock is blocked: if we have time, HOLD and wait for obstacle to clear
                if self.current_mode == PlannerMode.HOLD and self.mode_timer > self.hold_max_duration:
                    next_mode = PlannerMode.DETOUR
                    transition_reason = "Dock still blocked after HOLD timeout; initiating wide DETOUR"
                elif self.current_mode != PlannerMode.DETOUR:
                    next_mode = PlannerMode.HOLD
                    transition_reason = "Dock path blocked by moving obstacle; entering station-keeping HOLD"
            elif cert_result.reason == "insufficient_energy":
                next_mode = PlannerMode.RETURN
                self.returning_to_dock = True
                transition_reason = "Certificate energy margin depleted; emergency direct RETURN to dock"
            else:
                next_mode = PlannerMode.RETURN
                self.returning_to_dock = True
                transition_reason = f"Certificate invalid ({cert_result.reason}); triggering safe RETURN"
        elif cert_result.energy_margin_wh < self.return_margin_threshold_wh:
            next_mode = PlannerMode.RETURN
            self.returning_to_dock = True
            transition_reason = f"Certificate margin ({cert_result.energy_margin_wh:.1f} Wh) below safety threshold; returning to dock"
        elif min_obstacle_dist < self.obstacle_interaction_dist:
            # Active obstacle within interaction horizon
            next_mode = PlannerMode.AVOID
            transition_reason = f"Dynamic obstacle within {min_obstacle_dist:.1f} m; prioritizing safe separation"
        elif is_probing and not self.returning_to_dock:
            next_mode = PlannerMode.PROBE
            transition_reason = "Safety criteria met; executing active health diagnosis maneuver"
        elif self.returning_to_dock:
            # Continue return if obstacle cleared
            next_mode = PlannerMode.RETURN
            transition_reason = "Obstacle cleared; resuming RETURN to dock"
        else:
            # Normal default state
            if self.current_mode in (PlannerMode.AVOID, PlannerMode.HOLD, PlannerMode.DETOUR, PlannerMode.PROBE):
                next_mode = PlannerMode.MISSION
                transition_reason = "Obstacle cleared and certificate valid; resuming MISSION waypoint inspection"
            else:
                next_mode = PlannerMode.MISSION

        # Record discrete transition if changed
        if next_mode != prev_mode:
            self.current_mode = next_mode
            self.mode_timer = 0.0
            self.history.append(ModeTransitionEvent(
                timestamp=current_time,
                from_mode=prev_mode,
                to_mode=next_mode,
                reason=transition_reason,
            ))

        return self.current_mode
