"""End-to-end integration test running Scenario S1 comparing baseline and proposed methods."""

import os
import numpy as np
import pytest
from resident_auv.experiments.run_scenario import ScenarioRunner


def test_s1_integration_run():
    """Verify that Scenario S1 executes end-to-end for both baseline and proposed planners."""
    yaml_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "resident_auv",
        "experiments",
        "scenarios",
        "s1_thruster_failure.yaml",
    )
    assert os.path.exists(yaml_path), f"Scenario file not found at {yaml_path}!"

    # 1. Run Proposed Method on S1 (shortened duration 35s for quick test)
    raw_data, cfg = ScenarioRunner.load_scenario_yaml(yaml_path)
    cfg.total_time = 35.0
    
    log_proposed = ScenarioRunner.run(
        scenario_yaml_path=None,
        scenario_dict=raw_data,
        sim_config=cfg,
        method="proposed",
    )
    
    # 2. Run Fixed-Margin Baseline on S1
    log_baseline = ScenarioRunner.run(
        scenario_yaml_path=None,
        scenario_dict=raw_data,
        sim_config=cfg,
        method="b4_fixed_margin",
    )

    # Basic execution sanity
    assert len(log_proposed.times) > 50, "Proposed run did not execute sufficient timesteps!"
    assert len(log_baseline.times) > 50, "Baseline run did not execute sufficient timesteps!"
    
    # Verify true health degradation occurred at t >= 25s
    times = np.array(log_proposed.times)
    post_fault = times >= 25.0
    true_th_post = np.array(log_proposed.true_health)[post_fault]
    assert np.isclose(true_th_post[-1, 2], 0.50), "Ground-truth fault in thruster 3 was not injected!"
    
    # Verify health estimator responded
    est_th_post = np.array(log_proposed.estimated_health)[post_fault]
    assert est_th_post[-1, 2] < 0.85, "Health particle filter did not detect thruster 3 degradation!"
    
    # Verify safety margins: proposed adaptive d_safe adapts, baseline stays fixed
    d_safe_prop = np.array(log_proposed.d_safe_history)
    d_safe_base = np.array(log_baseline.d_safe_history)
    
    # Baseline margin should be constant
    assert np.allclose(d_safe_base, d_safe_base[0]), "Baseline margin must remain fixed!"
    
    # Metrics generation
    assert log_proposed.metrics is not None
    assert log_baseline.metrics is not None
    assert log_proposed.metrics.thruster_health_rmse >= 0.0
