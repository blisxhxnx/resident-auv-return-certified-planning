"""Batch experiment executor running multi-seed statistical benchmarks and exporting CSVs."""

from __future__ import annotations
import os
import time
import math
import pandas as pd
import numpy as np
from scipy import stats

from resident_auv.experiments.run_scenario import ScenarioRunner
from resident_auv.experiments.baselines import BaselineType


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion.
    
    Robust against small sample sizes and extreme (0% or 100%) proportions.
    """
    if total <= 0:
        return (0.0, 0.0)
    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    lower = max(0.0, centre - half_width)
    upper = min(1.0, centre + half_width)
    return (float(lower), float(upper))


def run_batch_evaluation(
    scenario_files: list[str] | None = None,
    methods: list[str] | None = None,
    num_seeds: int = 5,
    base_seed: int = 100,
    results_dir: str = "results",
    save_individual_logs: bool = False,
) -> pd.DataFrame:
    """Execute repeated trials across scenarios, methods, and recorded random seeds."""
    os.makedirs(results_dir, exist_ok=True)
    
    scenarios_dir = os.path.join(os.path.dirname(__file__), "scenarios")
    if scenario_files is None:
        scenario_files = [
            os.path.join(scenarios_dir, "s1_thruster_failure.yaml"),
            os.path.join(scenarios_dir, "s2_ambiguous_fault.yaml"),
            os.path.join(scenarios_dir, "s3_blocked_dock.yaml"),
            os.path.join(scenarios_dir, "s4_progressive_fouling.yaml"),
            os.path.join(scenarios_dir, "s5_multiple_obstacles.yaml"),
        ]

    if methods is None:
        methods = [
            "proposed",
            "conventional",
            "b4_fixed_margin",
            "b6_no_certificate",
            "b2_unaware_energy",
        ]

    records = []
    # Determine scenario-specific methods (b5_no_probing is specifically evaluated on S2)
    scenario_methods_map = {}
    total_runs = 0
    for scn_path in scenario_files:
        scn_base = os.path.splitext(os.path.basename(scn_path))[0]
        m_list = list(methods)
        if "s2" in scn_base and "b5_no_probing" not in m_list:
            m_list.append("b5_no_probing")
        scenario_methods_map[scn_path] = m_list
        total_runs += len(m_list) * num_seeds

    run_idx = 0
    t0 = time.time()

    print(f"=== Starting Batch Evaluation: {total_runs} total runs ({num_seeds} seeds/method) ===", flush=True)

    for scn_path in scenario_files:
        scn_base = os.path.splitext(os.path.basename(scn_path))[0]
        raw_data, scn_cfg_template = ScenarioRunner.load_scenario_yaml(scn_path)
        methods_for_scn = scenario_methods_map[scn_path]
        
        for method in methods_for_scn:
            actual_method = method
            
            for s_idx in range(num_seeds):
                seed = base_seed + s_idx
                run_idx += 1
                
                # Clone fresh simulation config preserving scenario-defined mission duration
                scn_cfg_seed = ScenarioRunner.load_scenario_yaml(scn_path)[1]
                scn_cfg_seed.seed = seed
                
                try:
                    log = ScenarioRunner.run(
                        scenario_yaml_path=None,
                        scenario_dict=raw_data,
                        sim_config=scn_cfg_seed,
                        method=actual_method,
                        override_seed=seed,
                        save_result=save_individual_logs,
                        results_dir=results_dir,
                    )
                    
                    m = log.metrics
                    rec = m.to_dict()
                    rec["scenario_id"] = scn_base
                    records.append(rec)
                    
                    status_str = "SUCCESS" if m.dock_return_success else ("COLLISION" if m.collision_occurred else "ABORT/HOLD")
                    print(
                        f"[{run_idx}/{total_runs}] {scn_base} | {actual_method} | Seed {seed} -> "
                        f"{status_str} (Margin: {m.energy_margin_at_dock_wh:.1f} Wh, Clear: {m.min_clearance_m:.2f} m, "
                        f"RMSE: {m.thruster_health_rmse:.3f})",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[{run_idx}/{total_runs}] ERROR on {scn_base} {actual_method} seed {seed}: {e}", flush=True)
                    records.append({
                        "scenario": scn_base,
                        "method": actual_method,
                        "seed": seed,
                        "dock_success": 0,
                        "collision": 1,
                        "min_clearance_m": 0.0,
                        "near_misses": 1,
                        "mission_fraction": 0.0,
                        "energy_used_wh": 0.0,
                        "margin_dock_wh": -99.0,
                        "detection_delay_s": -1.0,
                        "health_rmse": 1.0,
                        "mean_latency_ms": 0.0,
                        "cert_rejections": 0,
                        "t_mission_s": 0.0,
                        "t_avoid_s": 0.0,
                        "t_probe_s": 0.0,
                        "t_hold_s": 0.0,
                        "t_return_s": 0.0,
                        "scenario_id": scn_base,
                    })

    df = pd.DataFrame(records)
    csv_path = os.path.join(results_dir, "batch_experiment_results.csv")
    df.to_csv(csv_path, index=False)
    
    # Compute aggregate summary with Wilson confidence intervals
    sum_df = compute_summary_table(df)
    sum_csv_path = os.path.join(results_dir, "summary_metrics.csv")
    sum_df.to_csv(sum_csv_path, index=False)

    # Compute paired statistical comparisons
    paired_df = perform_paired_comparisons(df)
    paired_csv_path = os.path.join(results_dir, "statistical_comparisons.csv")
    paired_df.to_csv(paired_csv_path, index=False)
    
    elapsed = time.time() - t0
    print(f"=== Batch Evaluation Complete in {elapsed:.1f} s! ===")
    print(f"Saved run-level results: {csv_path}")
    print(f"Saved summary metrics:   {sum_csv_path}")
    print(f"Saved paired comparisons: {paired_csv_path}")
    
    return df


def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate statistical summary with rates, Wilson 95% CIs, and distributional metrics."""
    rows = []
    
    grouped = df.groupby(["scenario", "method"])
    for (scn, meth), grp in grouped:
        n = len(grp)
        succ = int(grp["dock_success"].sum())
        coll = int(grp["collision"].sum())
        
        succ_rate = succ / n
        succ_ci_low, succ_ci_high = wilson_score_interval(succ, n)
        
        coll_rate = coll / n
        coll_ci_low, coll_ci_high = wilson_score_interval(coll, n)
        
        clear_mean = grp["min_clearance_m"].mean()
        clear_std = grp["min_clearance_m"].std() if n > 1 else 0.0
        clear_min = grp["min_clearance_m"].min()
        
        nrg_used_mean = grp["energy_used_wh"].mean()
        nrg_used_std = grp["energy_used_wh"].std() if n > 1 else 0.0
        
        margin_mean = grp["margin_dock_wh"].mean()
        margin_std = grp["margin_dock_wh"].std() if n > 1 else 0.0
        
        rmse_mean = grp["health_rmse"].mean()
        rmse_std = grp["health_rmse"].std() if n > 1 else 0.0
        
        delay_valid = grp[grp["detection_delay_s"] >= 0]["detection_delay_s"]
        delay_mean = delay_valid.mean() if len(delay_valid) > 0 else -1.0
        delay_std = delay_valid.std() if len(delay_valid) > 1 else 0.0
        
        lat_mean = grp["mean_latency_ms"].mean()
        near_misses = int(grp["near_misses"].sum())
        
        rows.append({
            "scenario": scn,
            "method": meth,
            "runs": n,
            "dock_success_count": f"{succ}/{n}",
            "dock_success_pct": round(succ_rate * 100.0, 1),
            "dock_success_95ci": f"[{succ_ci_low*100.0:.1f}%, {succ_ci_high*100.0:.1f}%]",
            "collision_count": f"{coll}/{n}",
            "collision_pct": round(coll_rate * 100.0, 1),
            "collision_95ci": f"[{coll_ci_low*100.0:.1f}%, {coll_ci_high*100.0:.1f}%]",
            "near_misses_total": near_misses,
            "min_clearance_mean_m": round(clear_mean, 2),
            "min_clearance_std_m": round(clear_std, 2),
            "min_clearance_min_m": round(clear_min, 2),
            "energy_used_mean_wh": round(nrg_used_mean, 2),
            "energy_used_std_wh": round(nrg_used_std, 2),
            "margin_dock_mean_wh": round(margin_mean, 2),
            "margin_dock_std_wh": round(margin_std, 2),
            "detection_delay_mean_s": round(delay_mean, 2) if delay_mean >= 0 else None,
            "health_rmse_mean": round(rmse_mean, 4),
            "health_rmse_std": round(rmse_std, 4),
            "mean_latency_ms": round(lat_mean, 2),
        })
        
    return pd.DataFrame(rows)


def perform_paired_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """Perform matched-seed paired comparisons between Proposed and each baseline/ablation."""
    rows = []
    scenarios = df["scenario"].unique()
    
    for scn in scenarios:
        scn_df = df[df["scenario"] == scn]
        prop_df = scn_df[scn_df["method"] == "proposed"]
        if prop_df.empty:
            continue
            
        other_methods = [m for m in scn_df["method"].unique() if m != "proposed"]
        for m in other_methods:
            base_df = scn_df[scn_df["method"] == m]
            # Match on common seeds
            merged = pd.merge(prop_df, base_df, on="seed", suffixes=("_prop", "_base"))
            n_pairs = len(merged)
            if n_pairs < 2:
                continue
                
            # Clearance difference (proposed - baseline)
            diff_clear = merged["min_clearance_m_prop"] - merged["min_clearance_m_base"]
            mean_diff_clear = float(diff_clear.mean())
            t_stat_c, p_val_c = stats.ttest_rel(merged["min_clearance_m_prop"], merged["min_clearance_m_base"])
            
            # Energy margin difference (proposed - baseline)
            diff_margin = merged["margin_dock_wh_prop"] - merged["margin_dock_wh_base"]
            mean_diff_margin = float(diff_margin.mean())
            t_stat_m, p_val_m = stats.ttest_rel(merged["margin_dock_wh_prop"], merged["margin_dock_wh_base"])
            
            # Docking success difference
            succ_diff = int(merged["dock_success_prop"].sum()) - int(merged["dock_success_base"].sum())
            coll_diff = int(merged["collision_prop"].sum()) - int(merged["collision_base"].sum())
            
            rows.append({
                "scenario": scn,
                "comparison": f"Proposed vs {m}",
                "paired_seeds": n_pairs,
                "delta_clearance_mean_m": round(mean_diff_clear, 3),
                "clearance_p_value": round(float(p_val_c), 4) if not np.isnan(p_val_c) else 1.0,
                "delta_margin_mean_wh": round(mean_diff_margin, 3),
                "margin_p_value": round(float(p_val_m), 4) if not np.isnan(p_val_m) else 1.0,
                "dock_success_diff": succ_diff,
                "collision_diff": coll_diff,
            })
            
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df_res = run_batch_evaluation(num_seeds=3)
    sum_df = compute_summary_table(df_res)
    print("\nSummary Table:")
    print(sum_df.to_string())
