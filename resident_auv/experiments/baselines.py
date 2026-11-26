"""Baseline planners and ablation configurations."""

from __future__ import annotations
from enum import Enum
from resident_auv.planning.planner import ResidentAUVPlanner, PlannerConfig


class BaselineType(str, Enum):
    PROPOSED = "proposed"                       # Full integrated proposed method
    B4_FIXED_MARGIN = "b4_fixed_margin"         # Fixed safety distance (no health scaling)
    B6_NO_CERTIFICATE = "b6_no_certificate"     # Return-feasibility certificate disabled
    B5_NO_PROBING = "b5_no_probing"             # Active probing disabled
    B2_UNAWARE_ENERGY = "b2_unaware_energy"     # Assumes healthy actuators for energy budget
    B3_DECOUPLED = "b3_decoupled"               # Health adjusts control only; fixed margins & no cert
    CONVENTIONAL = "conventional"               # Health-unaware conventional baseline (fixed margin, no cert)


def get_planner_for_method(
    method: str | BaselineType,
    dock_pos: tuple[float, float] = (0.0, 0.0),
    waypoints: list[tuple[float, float]] | None = None,
    static_structures: list | None = None,
) -> ResidentAUVPlanner:
    """Instantiate a configured planner for the chosen baseline or proposed method."""
    method_str = method.value if isinstance(method, BaselineType) else str(method).lower()

    if method_str in ("proposed", "hercules"):
        cfg = PlannerConfig(
            enable_adaptive_margin=True,
            enable_return_certificate=True,
            enable_active_probing=True,
            enable_health_aware_mpc=True,
        )
    elif method_str in ("conventional", "baseline", "unaware"):
        cfg = PlannerConfig(
            enable_adaptive_margin=False, # Fixed baseline safety margin
            enable_return_certificate=False, # No return-feasibility certificate
            enable_active_probing=False,
            enable_health_aware_mpc=False, # Health-unaware nominal MPC
        )
    elif method_str in ("b4_fixed_margin", "fixed_margin"):
        cfg = PlannerConfig(
            enable_adaptive_margin=False, # Uses fixed baseline safety margin
            enable_return_certificate=True,
            enable_active_probing=False,
            enable_health_aware_mpc=True,
        )
    elif method_str in ("b6_no_certificate", "no_certificate"):
        cfg = PlannerConfig(
            enable_adaptive_margin=True,
            enable_return_certificate=False, # Certificate disabled
            enable_active_probing=False,
            enable_health_aware_mpc=True,
        )
    elif method_str in ("b5_no_probing", "no_probing"):
        cfg = PlannerConfig(
            enable_adaptive_margin=True,
            enable_return_certificate=True,
            enable_active_probing=False, # Probing disabled
            enable_health_aware_mpc=True,
        )
    elif method_str in ("b2_unaware_energy", "unaware_energy"):
        cfg = PlannerConfig(
            enable_adaptive_margin=True,
            enable_return_certificate=True,
            enable_active_probing=False,
            enable_health_aware_mpc=False, # Assumes 100% healthy actuators
        )
    elif method_str in ("b3_decoupled", "decoupled"):
        cfg = PlannerConfig(
            enable_adaptive_margin=False,
            enable_return_certificate=False,
            enable_active_probing=False,
            enable_health_aware_mpc=False,
        )
    else:
        raise ValueError(f"Unknown planning method '{method_str}'!")

    return ResidentAUVPlanner(
        config=cfg,
        dock_pos=dock_pos,
        waypoints=waypoints,
        static_structures=static_structures,
    )
