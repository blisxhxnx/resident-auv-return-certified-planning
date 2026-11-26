"""Simulation runner helper with caching for Streamlit dashboard."""

from __future__ import annotations
import os
import streamlit as st
import numpy as np

from resident_auv.experiments.run_scenario import ScenarioRunner, SimulationLog
from resident_auv.sim.world import SimulationConfig


@st.cache_data(show_spinner=False)
def run_simulation_cached(
    scenario_path: str,
    method: str,
    seed: int,
    fault_type: str,
    fault_time: float,
    fault_severity: float,
    current_vx: float,
    current_vy: float,
    capacity_wh: float,
    reserve_fraction: float,
) -> SimulationLog:
    """Run simulation with caching so changing visualization controls is instantaneous."""
    raw_data, cfg = ScenarioRunner.load_scenario_yaml(scenario_path)
    
    # Apply user overrides from dashboard controls
    cfg.seed = int(seed)
    cfg.fault_type = str(fault_type)
    cfg.fault_time = float(fault_time)
    cfg.fault_severity = float(fault_severity)
    
    # Override current
    raw_data["current"] = {
        "v_base_x": float(current_vx),
        "v_base_y": float(current_vy),
        "gust_tau": 8.0,
        "gust_sigma": 0.05,
    }
    
    # Override battery
    raw_data["battery"] = {
        "capacity_wh": float(capacity_wh),
        "initial_soc": 0.95,
        "reserve_fraction": float(reserve_fraction),
        "p_hotel": 25.0,
        "k_thrust": 0.85,
    }
    
    log = ScenarioRunner.run(
        scenario_yaml_path=None,
        scenario_dict=raw_data,
        sim_config=cfg,
        method=method,
        override_seed=seed,
    )
    return log
