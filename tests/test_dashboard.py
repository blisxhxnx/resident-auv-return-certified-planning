"""Automated tests for the unified single-page live simulation dashboard."""

from __future__ import annotations
import os
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from resident_auv.experiments.run_scenario import ScenarioRunner
from app.runner import run_simulation_cached
from app.views import (
    create_world_map_figure,
    create_thruster_health_figure,
    create_capability_wrench_figure,
    create_energy_certificate_figure,
)
from app.live_canvas import build_live_simulation_html

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s1_yaml = os.path.join(_root, "resident_auv", "experiments", "scenarios", "s1_thruster_failure.yaml")


@pytest.fixture(scope="module")
def sample_simulation_log():
    """Produce a quick simulation log for validating visualization builders."""
    raw_data, cfg = ScenarioRunner.load_scenario_yaml(_s1_yaml)
    cfg.total_time = 25.0
    return ScenarioRunner.run(None, raw_data, cfg, method="proposed", override_seed=42, save_result=False)


def test_dashboard_views_generate_figures(sample_simulation_log):
    """Verify that Plotly figure generators produce valid figures without error."""
    log = sample_simulation_log
    step_idx = min(20, len(log.times) - 1)

    fig_map = create_world_map_figure(log, step_idx)
    assert fig_map is not None
    assert len(fig_map.data) >= 5, "World map must contain dock, waypoints, trajectory, pose, and d_safe traces"

    fig_th = create_thruster_health_figure(log, step_idx)
    assert fig_th is not None
    assert len(fig_th.data) >= 8, "Health figure must contain true and estimated traces for all 4 thrusters"

    fig_cap = create_capability_wrench_figure(log, step_idx)
    assert fig_cap is not None
    assert len(fig_cap.data) >= 2, "Capability figure must show both healthy polytope and conservative envelope"

    fig_nrg = create_energy_certificate_figure(log, step_idx)
    assert fig_nrg is not None
    assert len(fig_nrg.data) >= 2, "Energy certificate figure must track battery SoC and return margin"


def test_live_canvas_html_builder(sample_simulation_log):
    """Verify that the 60 FPS live simulation HTML5 canvas builder outputs valid HTML and JSON."""
    log = sample_simulation_log
    html_code = build_live_simulation_html(log, height=650)
    assert html_code is not None
    assert "<canvas id=\"simCanvas\"></canvas>" in html_code
    assert "DATA =" in html_code
    assert "timeDisplay" in html_code
    assert "resizeCanvas" in html_code
    assert "error-overlay" in html_code
    assert "START NODE" in html_code
    assert "GOAL NODE (Dock)" in html_code
    assert "drawPillBadge" in html_code
    assert "requestAnimationFrame" in html_code
    assert "worldToScreen" in html_code


def test_single_page_dashboard_renders_cleanly(sample_simulation_log):
    """Verify that the unified single-page live cockpit renders with zero exceptions."""
    app_path = os.path.join(_root, "app", "streamlit_app.py")
    at = AppTest.from_file(app_path)

    # Preload session state to render instantly
    at.session_state["latest_log"] = sample_simulation_log

    at.run(timeout=15)
    assert len(at.exception) == 0, f"Single-page dashboard raised unhandled exception: {at.exception}"

    titles = [t.value for t in at.title]
    assert any("Resident AUV" in t and "Live Simulation" in t for t in titles)

    # Verify sidebar toggles exist
    assert len(at.sidebar.selectbox) >= 2, "Sidebar must have scenario and method selectors"
    assert len(at.sidebar.slider) >= 4, "Sidebar must have sliders for fault severity, time, and currents"
