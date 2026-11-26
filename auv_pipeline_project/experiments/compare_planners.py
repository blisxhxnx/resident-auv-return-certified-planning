"""Repeatable scientific benchmark experiment comparing Dijkstra and LPA* planners.

Evaluates initial computation time, incremental replanning time, vertex expansions,
optimality preservation, collision freedom, and edge-cost changes.
"""

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from ..config import PlanningConfig, WorldConfig
from ..environment.obstacles import ObstacleManager
from ..environment.ocean_currents import OceanCurrentField
from ..planning.graph import NavigationGraph, Node
from ..planning.dijkstra import DijkstraPlanner, DijkstraResult
from ..planning.lpa_star import LPAStarPlanner, LPAStarResult
from ..planning.path_utils import path_cost, path_length, validate_path_collision_free


@dataclass
class BenchmarkRecord:
    scenario_name: str
    dijkstra_time_ms: float
    lpa_time_ms: float
    dijkstra_expansions: int
    lpa_expansions: int
    dijkstra_cost: float
    lpa_cost: float
    cost_matched: bool
    path_valid: bool
    speedup_factor: float


def run_benchmark_experiments(save_plot_path: str = "planner_comparison.png") -> List[BenchmarkRecord]:
    """Execute all benchmark scenarios and generate report and summary figures."""
    print("\n================================================================================")
    print("      DIJKSTRA vs LPA* REPEATABLE BENCHMARK SUITE - AUV PIPELINE PLANNING       ")
    print("================================================================================")

    records: List[BenchmarkRecord] = []

    # ---------------- SCENARIO 1: Cold Start Initial Planning ----------------
    print("\n--- [Scenario 1] Cold Start Initial Planning ---")
    w_cfg = WorldConfig()
    p_cfg = PlanningConfig()
    obs_mgr = ObstacleManager(safety_clearance=p_cfg.safety_clearance)
    curr_fld = OceanCurrentField()
    graph = NavigationGraph(w_cfg, p_cfg, curr_fld, obs_mgr)

    start = graph.world_to_grid(*w_cfg.start_pos)
    goal = graph.world_to_grid(*w_cfg.goal_pos)

    d_planner = DijkstraPlanner(graph)
    lpa_planner = LPAStarPlanner(graph, heuristic_type=p_cfg.heuristic_type,
                                min_cost_factor=curr_fld.min_cost_factor)

    # Dijkstra initial
    t0 = time.perf_counter()
    d_res = d_planner.plan(start, goal)
    d_time = (time.perf_counter() - t0) * 1000.0

    # LPA* initial
    t0 = time.perf_counter()
    lpa_res = lpa_planner.plan_initial(start, goal)
    lpa_time = (time.perf_counter() - t0) * 1000.0

    cost_match = math.isclose(d_res.cost, lpa_res.cost, abs_tol=1e-4)
    path_valid = validate_path_collision_free(lpa_res.path, graph) and validate_path_collision_free(d_res.path, graph)
    speedup = (d_time / lpa_time) if lpa_time > 0 else 1.0

    records.append(BenchmarkRecord(
        scenario_name="1. Cold Start Initial",
        dijkstra_time_ms=d_time,
        lpa_time_ms=lpa_time,
        dijkstra_expansions=d_res.expanded_nodes,
        lpa_expansions=lpa_res.expanded_nodes,
        dijkstra_cost=d_res.cost,
        lpa_cost=lpa_res.cost,
        cost_matched=cost_match,
        path_valid=path_valid,
        speedup_factor=speedup
    ))
    print(f"Dijkstra : Time={d_time:.2f} ms | Expansions={d_res.expanded_nodes} | Cost={d_res.cost:.4f}")
    print(f"LPA*     : Time={lpa_time:.2f} ms | Expansions={lpa_res.expanded_nodes} | Cost={lpa_res.cost:.4f}")
    print(f"Cost Match Verified: {cost_match} | Valid: {path_valid}")

    # ---------------- SCENARIO 2: Local Obstacle Insertion (Rock on Path) ----------------
    print("\n--- [Scenario 2] Dynamic Obstacle Insertion (Detour Required) ---")
    # Identify a node directly along the current path
    mid_idx = len(lpa_res.path) // 2
    block_node = lpa_res.path[mid_idx]
    bx, by = graph.grid_to_world(block_node)

    # Insert rock
    obs_mgr.add_obstacle(bx, by, radius=1.2, is_dynamic=True)
    changed_edges = graph.update_obstacles()

    # LPA* Incremental Replan (Reusing previous state!)
    t0 = time.perf_counter()
    lpa_replan = lpa_planner.replan_incremental(changed_edges)
    lpa_replan_time = (time.perf_counter() - t0) * 1000.0

    # Dijkstra Full Recompute from scratch
    t0 = time.perf_counter()
    d_replan = d_planner.plan(start, goal)
    d_replan_time = (time.perf_counter() - t0) * 1000.0

    cost_match = math.isclose(d_replan.cost, lpa_replan.cost, abs_tol=1e-4)
    path_valid = validate_path_collision_free(lpa_replan.path, graph) and validate_path_collision_free(d_replan.path, graph)
    speedup = (d_replan_time / lpa_replan_time) if lpa_replan_time > 0 else 1.0

    records.append(BenchmarkRecord(
        scenario_name="2. Obstacle Insertion",
        dijkstra_time_ms=d_replan_time,
        lpa_time_ms=lpa_replan_time,
        dijkstra_expansions=d_replan.expanded_nodes,
        lpa_expansions=lpa_replan.expanded_nodes,
        dijkstra_cost=d_replan.cost,
        lpa_cost=lpa_replan.cost,
        cost_matched=cost_match,
        path_valid=path_valid,
        speedup_factor=speedup
    ))
    print(f"Dijkstra : Time={d_replan_time:.2f} ms | Expansions={d_replan.expanded_nodes} | Cost={d_replan.cost:.4f}")
    print(f"LPA*     : Time={lpa_replan_time:.2f} ms | Expansions={lpa_replan.expanded_nodes} | Cost={lpa_replan.cost:.4f}")
    print(f"Cost Match Verified: {cost_match} | Valid: {path_valid} | LPA* Expansion Ratio: {lpa_replan.expanded_nodes}/{d_replan.expanded_nodes}")

    # ---------------- SCENARIO 3: Dynamic Obstacle Removal (Opening Shortcut) ----------------
    print("\n--- [Scenario 3] Dynamic Obstacle Removal (Opening Shortcut) ---")
    # Remove the rock we just placed
    dyn_obs = obs_mgr.get_dynamic_obstacles()
    if dyn_obs:
        obs_mgr.remove_obstacle(dyn_obs[-1].id)
    changed_edges = graph.update_obstacles()

    # LPA* Incremental Replan
    t0 = time.perf_counter()
    lpa_rem = lpa_planner.replan_incremental(changed_edges)
    lpa_rem_time = (time.perf_counter() - t0) * 1000.0

    # Dijkstra Full Recompute
    t0 = time.perf_counter()
    d_rem = d_planner.plan(start, goal)
    d_rem_time = (time.perf_counter() - t0) * 1000.0

    cost_match = math.isclose(d_rem.cost, lpa_rem.cost, abs_tol=1e-4)
    path_valid = validate_path_collision_free(lpa_rem.path, graph) and validate_path_collision_free(d_rem.path, graph)
    speedup = (d_rem_time / lpa_rem_time) if lpa_rem_time > 0 else 1.0

    records.append(BenchmarkRecord(
        scenario_name="3. Obstacle Removal",
        dijkstra_time_ms=d_rem_time,
        lpa_time_ms=lpa_rem_time,
        dijkstra_expansions=d_rem.expanded_nodes,
        lpa_expansions=lpa_rem.expanded_nodes,
        dijkstra_cost=d_rem.cost,
        lpa_cost=lpa_rem.cost,
        cost_matched=cost_match,
        path_valid=path_valid,
        speedup_factor=speedup
    ))
    print(f"Dijkstra : Time={d_rem_time:.2f} ms | Expansions={d_rem.expanded_nodes} | Cost={d_rem.cost:.4f}")
    print(f"LPA*     : Time={lpa_rem_time:.2f} ms | Expansions={lpa_rem.expanded_nodes} | Cost={lpa_rem.cost:.4f}")
    print(f"Cost Match Verified: {cost_match} | Valid: {path_valid}")

    # ---------------- SCENARIO 4: Ocean Current Perturbation ----------------
    print("\n--- [Scenario 4] Ocean Current Direction Shift ---")
    curr_fld.shift_current(math.radians(35.0), speed_multiplier=1.2)
    changed_cur_edges = graph.update_ocean_currents()

    # LPA* Incremental Replan
    t0 = time.perf_counter()
    lpa_cur = lpa_planner.replan_incremental(changed_cur_edges)
    lpa_cur_time = (time.perf_counter() - t0) * 1000.0

    # Dijkstra Full Recompute
    t0 = time.perf_counter()
    d_cur = d_planner.plan(start, goal)
    d_cur_time = (time.perf_counter() - t0) * 1000.0

    cost_match = math.isclose(d_cur.cost, lpa_cur.cost, abs_tol=1e-4)
    path_valid = validate_path_collision_free(lpa_cur.path, graph) and validate_path_collision_free(d_cur.path, graph)
    speedup = (d_cur_time / lpa_cur_time) if lpa_cur_time > 0 else 1.0

    records.append(BenchmarkRecord(
        scenario_name="4. Current Shift",
        dijkstra_time_ms=d_cur_time,
        lpa_time_ms=lpa_cur_time,
        dijkstra_expansions=d_cur.expanded_nodes,
        lpa_expansions=lpa_cur.expanded_nodes,
        dijkstra_cost=d_cur.cost,
        lpa_cost=lpa_cur.cost,
        cost_matched=cost_match,
        path_valid=path_valid,
        speedup_factor=speedup
    ))
    print(f"Dijkstra : Time={d_cur_time:.2f} ms | Expansions={d_cur.expanded_nodes} | Cost={d_cur.cost:.4f}")
    print(f"LPA*     : Time={lpa_cur_time:.2f} ms | Expansions={lpa_cur.expanded_nodes} | Cost={lpa_cur.cost:.4f}")
    print(f"Cost Match Verified: {cost_match} | Valid: {path_valid}")

    # ---------------- SCENARIO 5: Complete Blockade (No-Path Condition) ----------------
    print("\n--- [Scenario 5] Complete Corridor Blockade (Unreachable Goal) ---")
    # Build a solid vertical wall of obstacles across column gx = 36
    wall_x = 36.0
    for y_coord in np.arange(0.0, 25.0, 1.2):
        obs_mgr.add_obstacle(wall_x, float(y_coord), radius=0.8, is_dynamic=True)
    changed_wall_edges = graph.update_obstacles()

    # LPA* Replan
    t0 = time.perf_counter()
    lpa_wall = lpa_planner.replan_incremental(changed_wall_edges)
    lpa_wall_time = (time.perf_counter() - t0) * 1000.0

    # Dijkstra Replan
    t0 = time.perf_counter()
    d_wall = d_planner.plan(start, goal)
    d_wall_time = (time.perf_counter() - t0) * 1000.0

    both_unreachable = (d_wall.cost == float('inf') and lpa_wall.cost == float('inf') and
                        not d_wall.success and not lpa_wall.success)

    records.append(BenchmarkRecord(
        scenario_name="5. Total Blockade",
        dijkstra_time_ms=d_wall_time,
        lpa_time_ms=lpa_wall_time,
        dijkstra_expansions=d_wall.expanded_nodes,
        lpa_expansions=lpa_wall.expanded_nodes,
        dijkstra_cost=float('inf'),
        lpa_cost=float('inf'),
        cost_matched=both_unreachable,
        path_valid=True,
        speedup_factor=d_wall_time / lpa_wall_time if lpa_wall_time > 0 else 1.0
    ))
    print(f"Dijkstra : Time={d_wall_time:.2f} ms | Success={d_wall.success} | Cost=INF")
    print(f"LPA*     : Time={lpa_wall_time:.2f} ms | Success={lpa_wall.success} | Cost=INF")
    print(f"Both Detected Unreachable Correctly: {both_unreachable}")

    # ---------------- Print Summary Table ----------------
    print("\n" + "=" * 95)
    print(f"{'Scenario':<25} | {'Dijkstra Time':<13} | {'LPA* Time':<10} | {'Dijkstra Exp':<12} | {'LPA* Exp':<9} | {'Cost Match':<10}")
    print("=" * 95)
    for rec in records:
        print(f"{rec.scenario_name:<25} | {rec.dijkstra_time_ms:>9.2f} ms | {rec.lpa_time_ms:>7.2f} ms | {rec.dijkstra_expansions:>12} | {rec.lpa_expansions:>9} | {str(rec.cost_matched):<10}")
    print("=" * 95)

    print("\nKEY ALGORITHMIC INSIGHT:")
    print("LPA* reuses previous search state, drastically reducing vertex expansions for local")
    print("obstacle modifications (e.g., Scenario 2 & 3). However, for broad global cost modifications")
    print("(such as Scenario 4 ocean current shifts affecting almost every edge), LPA* must propagate")
    print("cost revisions broadly, illustrating that LPA*'s advantage is maximal under localized changes.")

    # ---------------- Save Benchmark Comparison Chart ----------------
    _generate_benchmark_plots(records, save_plot_path)

    return records


def _generate_benchmark_plots(records: List[BenchmarkRecord], save_path: str):
    """Plot runtime and vertex expansion comparisons."""
    scenarios = [r.scenario_name for r in records]
    d_times = [r.dijkstra_time_ms for r in records]
    l_times = [r.lpa_time_ms for r in records]
    d_exps = [r.dijkstra_expansions for r in records]
    l_exps = [r.lpa_expansions for r in records]

    x = np.arange(len(scenarios))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Subplot 1: Computation Time
    ax1.bar(x - width/2, d_times, width, label='Dijkstra (Scratch)', color='#0077b6')
    ax1.bar(x + width/2, l_times, width, label='LPA* (Incremental)', color='#2b9348')
    ax1.set_ylabel('Execution Time (milliseconds)', fontsize=11, fontweight='bold')
    ax1.set_title('Planner Execution Time Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=20, ha='right', fontsize=9)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Subplot 2: Vertices Processed / Expanded
    ax2.bar(x - width/2, d_exps, width, label='Dijkstra Expansions', color='#0077b6')
    ax2.bar(x + width/2, l_exps, width, label='LPA* Expansions', color='#2b9348')
    ax2.set_ylabel('Vertices Expanded', fontsize=11, fontweight='bold')
    ax2.set_title('Vertex Expansions Comparison', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=20, ha='right', fontsize=9)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\n[Benchmark Chart] Saved comparison visualization to {save_path}")


if __name__ == "__main__":
    run_benchmark_experiments()
