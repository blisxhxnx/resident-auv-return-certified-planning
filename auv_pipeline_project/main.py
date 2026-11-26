"""Main application entry point for AUV Pipeline Inspection Simulation.

Usage:
    python -m auv_pipeline_project.main
    python -m auv_pipeline_project.main --headless
    python -m auv_pipeline_project.main --benchmark
"""

import argparse
import sys

from auv_pipeline_project.config import PlanningConfig, SimulationConfig, WorldConfig
from auv_pipeline_project.simulation.simulation_loop import SimulationEngine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Energy-Aware Dynamic Replanning of an AUV for Subsea Pipeline Inspection"
    )
    parser.add_argument("--headless", action="store_true",
                        help="Run PyBullet in DIRECT mode without 3D GUI window")
    parser.add_argument("--max-steps", type=int, default=1600,
                        help="Maximum simulation frames to run (default: 1600)")
    parser.add_argument("--no-auto-replan", action="store_true",
                        help="Disable automatic mid-route rockfall trigger")
    parser.add_argument("--dashboard", action="store_true",
                        help="Show interactive live Matplotlib metrics dashboard")
    parser.add_argument("--benchmark", action="store_true",
                        help="Execute the Dijkstra vs LPA* benchmark comparison suite")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.benchmark:
        print("[Launcher] Launching benchmark comparison suite...")
        from auv_pipeline_project.experiments.compare_planners import run_benchmark_experiments
        run_benchmark_experiments()
        return

    sim_cfg = SimulationConfig(
        gui=not args.headless,
        auto_trigger_replan=not args.no_auto_replan
    )

    print("================================================================================")
    print("   AUV SUBSEA PIPELINE INSPECTION - STAGE 1 SIMULATION & DYNAMIC REPLANNING     ")
    print("================================================================================")
    print(f" Mode: {'HEADLESS (DIRECT)' if args.headless else '3D VISUAL (PyBullet GUI)'}")
    print(f" Dynamic Replanning Trigger: {'ENABLED (mid-route rockfall)' if not args.no_auto_replan else 'MANUAL ONLY'}")
    print(" Starting simulation...\n")

    engine = SimulationEngine(
        sim_cfg=sim_cfg,
        use_gui=not args.headless,
        interactive_dashboard=args.dashboard
    )

    try:
        engine.run_demonstration(max_steps=args.max_steps, save_snapshot_at_end=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
