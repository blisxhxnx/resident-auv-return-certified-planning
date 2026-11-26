"""Automated unit and integration tests for the live visualizer and video recorder."""

from __future__ import annotations
import os
import tempfile
import numpy as np
import pytest

from resident_auv.visualizer.live_viewer import LiveSimulationViewer


def test_visualizer_initialization_and_transforms():
    """Verify coordinate transforms and viewport geometry."""
    scn_path = "resident_auv/experiments/scenarios/s1_thruster_failure.yaml"
    viewer = LiveSimulationViewer(
        scenario_yaml_path=scn_path,
        method="proposed",
        seed=42,
        headless=True,
    )

    assert viewer.view_w > 0
    assert viewer.view_h > 0

    # Test coordinate mapping and round-trip invertibility
    x_test, y_test = 15.0, 5.0
    px, py = viewer.world_to_screen(x_test, y_test)
    x_rec, y_rec = viewer.screen_to_world(px, py)

    assert abs(x_test - x_rec) < 0.1
    assert abs(y_test - y_rec) < 0.1


def test_visualizer_stepping_and_rendering():
    """Verify physics stepping, planning update, wake emission, and rendering pipeline."""
    scn_path = "resident_auv/experiments/scenarios/s1_thruster_failure.yaml"
    viewer = LiveSimulationViewer(
        scenario_yaml_path=scn_path,
        method="proposed",
        seed=42,
        headless=True,
    )

    # Step simulation 5 times
    for _ in range(5):
        viewer.step_simulation()

    assert viewer.step_counter == 5
    assert viewer.world.current_time > 0.0
    assert viewer.step_out is not None

    # Render frame to headless surface
    viewer.render()
    assert viewer.screen.get_width() == 1280
    assert viewer.screen.get_height() == 800


def test_visualizer_short_video_recording():
    """Verify off-screen headless video encoding to MP4 using OpenCV."""
    scn_path = "resident_auv/experiments/scenarios/s1_thruster_failure.yaml"
    viewer = LiveSimulationViewer(
        scenario_yaml_path=scn_path,
        method="proposed",
        seed=42,
        headless=True,
    )
    viewer.sim_cfg.total_time = 1.0  # 1.0 second simulation

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        viewer.record_to_video(output_path=tmp_path, fps=15, speed_multiplier=2.0)
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 1000  # Non-empty video file
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
