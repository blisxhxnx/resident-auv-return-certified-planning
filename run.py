#!/usr/bin/env python3
"""Master CLI entry point for the Resident AUV research project."""

from __future__ import annotations
import argparse
import os
import sys

# Ensure vendor directory and current directory are on sys.path
_cur_dir = os.path.dirname(os.path.abspath(__file__))
_vendor = os.path.join(_cur_dir, "vendor")
if os.path.exists(_vendor) and _vendor not in sys.path:
    sys.path.insert(0, _vendor)
if _cur_dir not in sys.path:
    sys.path.insert(0, _cur_dir)

if hasattr(os, "add_dll_directory"):
    _casadi_dir = os.path.join(_vendor, "casadi")
    if os.path.exists(_casadi_dir):
        try:
            os.add_dll_directory(_casadi_dir)
        except Exception:
            pass

from resident_auv.experiments.run_scenario import ScenarioRunner
from resident_auv.experiments.run_batch import run_batch_evaluation, compute_summary_table
from resident_auv.experiments.plots import plot_simulation_summary, plot_side_by_side_comparison


def main():
    parser = argparse.ArgumentParser(
        description="Health-Belief-Conditioned Return-Certified Resident AUV Simulator"
    )
    parser.add_argument("--test", action="store_true", help="Run full automated pytest test suite")
    parser.add_argument("--scenario", type=str, default="s1", help="Scenario to run (s1, s2, s3, s4, s5)")
    parser.add_argument("--method", type=str, default="proposed", help="Planner method (proposed, b4_fixed_margin, b6_no_certificate, etc.)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for simulation run")
    parser.add_argument("--compare", action="store_true", help="Run baseline vs proposed side-by-side comparison on scenario")
    parser.add_argument("--batch", action="store_true", help="Run batch evaluation over multiple seeds and export CSV")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds for batch evaluation")
    parser.add_argument("--live", action="store_true", help="Launch interactive 2D live simulation window (Pygame)")
    parser.add_argument("--record", action="store_true", help="Record simulation headless to high-definition MP4 video")
    parser.add_argument("--output", type=str, default=None, help="Output file path for video recording or plots")
    parser.add_argument("--app", action="store_true", help="Launch interactive Streamlit research dashboard (live 3D graph simulation)")
    parser.add_argument("--live3d", action="store_true", help="Launch only the live 3D graph simulation in the browser (no Streamlit)")
    parser.add_argument("--port", type=int, default=None, help="Port for the Streamlit dashboard (default: first free from 8501)")

    args = parser.parse_args()

    # 1. Run Tests
    if args.test:
        import pytest
        import faulthandler
        faulthandler.disable()
        print("=== Running Resident AUV Automated Pytest Suite ===")
        exit_code = pytest.main(["tests", "-ra", "-q", "-s", "-p", "no:faulthandler"])
        sys.exit(exit_code)

    # 2. Launch Streamlit Dashboard
    if args.app:
        app_path = os.path.join(_cur_dir, "app", "streamlit_app.py")
        print(f"=== Launching Streamlit Research Dashboard from {app_path} ===")
        import subprocess
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([_cur_dir, _vendor, env.get("PYTHONPATH", "")])
        cmd = [sys.executable, "-m", "streamlit", "run", app_path]
        if args.port is not None:
            cmd += ["--server.port", str(args.port)]
        subprocess.run(cmd, check=True, cwd=_cur_dir, env=env)
        return

    # 2b. Standalone live 3D simulation (engine + HTTP service, opens the browser)
    if args.live3d:
        import time
        import webbrowser
        from app.live_server import LiveService
        svc = LiveService(scenario=args.scenario.lower(), method=args.method, seed=args.seed)
        print(f"=== Live 3D graph simulation running at {svc.url} (Ctrl+C to stop) ===")
        webbrowser.open(svc.url)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            svc.shutdown()
        return

    # Map scenario shortcut to file
    scn_file_map = {
        "s1": "s1_thruster_failure.yaml",
        "s2": "s2_ambiguous_fault.yaml",
        "s3": "s3_blocked_dock.yaml",
        "s4": "s4_progressive_fouling.yaml",
        "s5": "s5_multiple_obstacles.yaml",
    }
    scn_file = scn_file_map.get(args.scenario.lower(), f"{args.scenario}.yaml")
    scn_path = os.path.join(_cur_dir, "resident_auv", "experiments", "scenarios", scn_file)
    
    if not os.path.exists(scn_path):
        print(f"Error: Scenario file not found at {scn_path}!")
        sys.exit(1)

    # 3. Interactive Live Simulation
    if args.live:
        from resident_auv.visualizer.live_viewer import LiveSimulationViewer
        print(f"=== Launching Live Desktop Simulator: {args.scenario.upper()} [{args.method.upper()}] ===")
        print("Controls: [SPACE]=Pause/Resume | [1][2][5]=Speed | [M]=Toggle Baseline | [F]=Inject Fault | [R]=Reset | [ESC]=Exit")
        viewer = LiveSimulationViewer(
            scenario_yaml_path=scn_path,
            method=args.method,
            seed=args.seed,
            headless=False,
        )
        viewer.run_live()
        return

    # 4. Video Recording
    if args.record:
        from resident_auv.visualizer.live_viewer import LiveSimulationViewer
        out_vid = args.output or os.path.join(_cur_dir, "results", f"{args.scenario}_{args.method}_live.mp4")
        print(f"=== Recording Simulation to Video: {out_vid} ===")
        viewer = LiveSimulationViewer(
            scenario_yaml_path=scn_path,
            method=args.method,
            seed=args.seed,
            headless=True,
        )
        viewer.record_to_video(output_path=out_vid, fps=30, speed_multiplier=2.0)
        return

    # 5. Batch Evaluation
    if args.batch:
        print(f"=== Running Batch Benchmark ({args.seeds} seeds per scenario/method) ===")
        df = run_batch_evaluation(num_seeds=args.seeds, base_seed=args.seed)
        sum_table = compute_summary_table(df)
        print("\nSummary Table:")
        print(sum_table.to_string())
        from resident_auv.experiments.plots import plot_batch_metrics_distributions
        saved_plots = plot_batch_metrics_distributions(df)
        print(f"\nGenerated {len(saved_plots)} statistical distribution plots in results/:")
        for p in saved_plots:
            print(f"  - {p}")
        return

    # 4. Side-by-side comparison
    if args.compare:
        print(f"=== Running Benchmark Comparison: Proposed vs Baseline on {args.scenario.upper()} (Seed {args.seed}) ===")
        print("Executing Proposed Method...")
        log_prop = ScenarioRunner.run(scenario_yaml_path=scn_path, method="proposed", override_seed=args.seed)
        print(f"Proposed: Dock Success={log_prop.metrics.dock_return_success}, Collision={log_prop.metrics.collision_occurred}, Min Clear={log_prop.metrics.min_clearance_m:.2f} m")

        print("Executing Conventional Fixed-Margin Baseline...")
        log_base = ScenarioRunner.run(scenario_yaml_path=scn_path, method="b4_fixed_margin", override_seed=args.seed)
        print(f"Baseline: Dock Success={log_base.metrics.dock_return_success}, Collision={log_base.metrics.collision_occurred}, Min Clear={log_base.metrics.min_clearance_m:.2f} m")

        out_img = os.path.join(_cur_dir, "results", f"{args.scenario}_comparison.png")
        plot_side_by_side_comparison(log_prop, log_base, output_path=out_img)
        print(f"Saved side-by-side comparison plot to {out_img}")
        return

    # 5. Single Scenario Execution
    print(f"=== Executing Scenario {args.scenario.upper()} with Method '{args.method}' (Seed {args.seed}) ===")
    log = ScenarioRunner.run(
        scenario_yaml_path=scn_path,
        method=args.method,
        override_seed=args.seed,
        save_result=True,
    )
    
    m = log.metrics
    print("\n--- Mission Summary ---")
    print(f"Scenario:              {m.scenario_name}")
    print(f"Method:                {m.method_name}")
    print(f"Dock Return Success:   {'YES' if m.dock_return_success else 'NO'}")
    print(f"Collision Occurred:    {'YES' if m.collision_occurred else 'NO'}")
    print(f"Minimum Clearance:     {m.min_clearance_m:.2f} m")
    print(f"Near Misses (<0.4m):   {m.near_miss_count}")
    print(f"Total Energy Consumed: {m.total_energy_used_wh:.1f} Wh")
    print(f"Docking Energy Margin: {m.energy_margin_at_dock_wh:.1f} Wh")
    print(f"Fault Detection Delay: {m.time_to_detect_fault_sec:.1f} s")
    print(f"Health Estimate RMSE:  {m.thruster_health_rmse:.4f}")
    
    out_plot = os.path.join(_cur_dir, "results", f"{args.scenario}_{args.method}_summary.png")
    plot_simulation_summary(log, output_path=out_plot)
    print(f"Saved summary plot to {out_plot}")


if __name__ == "__main__":
    main()
