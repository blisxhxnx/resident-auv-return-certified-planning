"""Publication-quality static analysis plotting functions."""

from __future__ import annotations
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from resident_auv.experiments.run_scenario import SimulationLog


def plot_simulation_summary(log: SimulationLog, output_path: str = "results/s1_summary_plot.png") -> str:
    """Generate comprehensive 4-panel static research plot of an executed simulation."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    times = np.array(log.times)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{log.scenario_name} — {log.method_name.upper()} PLANNER", fontsize=14, fontweight="bold")

    # Panel 1: World Map Trajectory
    ax_map = axes[0, 0]
    ax_map.set_title("Planar AUV Trajectory & Infrastructure")
    ax_map.plot(log.auv_x, log.auv_y, "b-", lw=2, label="AUV Path")
    ax_map.plot(log.auv_x[0], log.auv_y[0], "go", markersize=8, label="Start")
    ax_map.plot(log.config.dock_x, log.config.dock_y, "ms", markersize=10, label="Dock")
    
    # Waypoints
    if log.config.waypoints:
        wps = np.array(log.config.waypoints)
        ax_map.plot(wps[:, 0], wps[:, 1], "r*", markersize=10, label="Inspection Waypoints")

    # Static structures
    for sx, sy, srad, stype in log.config.structures:
        circ = plt.Circle((sx, sy), srad, color="gray", alpha=0.5)
        ax_map.add_patch(circ)
        ax_map.text(sx, sy, stype, fontsize=8, ha="center")

    # Obstacle trajectory
    if log.obstacles_positions:
        obs_ids = list(log.obstacles_positions[0].keys())
        for oid in obs_ids:
            obs_traj = np.array([step[oid] for step in log.obstacles_positions])
            ax_map.plot(obs_traj[:, 0], obs_traj[:, 1], "r--", lw=1.5, label=f"Obstacle ({oid})")
            ax_map.plot(obs_traj[-1, 0], obs_traj[-1, 1], "ro", markersize=6)

    ax_map.set_xlabel("X East (m)")
    ax_map.set_ylabel("Y North (m)")
    ax_map.grid(True, alpha=0.3)
    ax_map.legend(fontsize=8, loc="upper left")

    # Panel 2: Actuator Health Belief vs Simulator Ground Truth
    ax_th = axes[0, 1]
    ax_th.set_title("Thruster Health: Estimated Posterior vs True (Simulator Only)")
    true_th = np.array(log.true_health)
    est_th = np.array(log.estimated_health)
    p05_th = np.array(log.p05_health)
    p95_th = np.array(log.p95_health)
    
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    labels = ["Thruster 1", "Thruster 2", "Thruster 3 (Fault)", "Thruster 4"]
    
    for i in range(4):
        # Ground truth
        ax_th.plot(times, true_th[:, i], color=colors[i], ls="--", lw=1.5, alpha=0.8, label=f"{labels[i]} True")
        # Posterior mean
        ax_th.plot(times, est_th[:, i], color=colors[i], ls="-", lw=2, label=f"{labels[i]} Est")
        # 5th-95th percentile confidence interval
        ax_th.fill_between(times, p05_th[:, i], p95_th[:, i], color=colors[i], alpha=0.15)

    if log.config.fault_type != "none":
        ax_th.axvline(log.config.fault_time, color="black", ls=":", label="Fault Injection")

    ax_th.set_ylim(-0.05, 1.1)
    ax_th.set_xlabel("Time (s)")
    ax_th.set_ylabel("Effectiveness theta in [0, 1]")
    ax_th.grid(True, alpha=0.3)
    ax_th.legend(fontsize=7, loc="lower left", ncol=2)

    # Panel 3: Dynamic Obstacle Clearance & Adaptive Safety Margin
    ax_clr = axes[1, 0]
    ax_clr.set_title("Obstacle Clearance & Adaptive Safety Margin d_safe")
    ax_clr.plot(times, log.min_clearances, "g-", lw=2, label="Measured Clearance (m)")
    ax_clr.plot(times, log.d_safe_history, "r--", lw=1.5, label="Adaptive Margin d_safe (m)")
    ax_clr.axhline(0.0, color="red", lw=2, ls="-", alpha=0.7, label="Collision Threshold (0 m)")
    
    # Shade collision zone
    ax_clr.axhspan(-5.0, 0.0, color="red", alpha=0.1)
    ax_clr.set_xlabel("Time (s)")
    ax_clr.set_ylabel("Distance (m)")
    ax_clr.set_ylim(-0.5, max(10.0, float(np.max(log.d_safe_history)) + 2.0))
    ax_clr.grid(True, alpha=0.3)
    ax_clr.legend(fontsize=8, loc="upper right")

    # Panel 4: Energy Budget and Return-Feasibility Certificate Margin
    ax_nrg = axes[1, 1]
    ax_nrg.set_title("Energy State & Certified Dock-Return Margin")
    soc_pct = np.array(log.battery_soc) * 100.0
    margin_wh = np.array(log.cert_margin_wh)
    
    color_soc = "tab:blue"
    ax_nrg.set_xlabel("Time (s)")
    ax_nrg.set_ylabel("Battery State of Charge (%)", color=color_soc)
    line1 = ax_nrg.plot(times, soc_pct, color=color_soc, lw=2, label="Battery SoC (%)")
    ax_nrg.tick_params(axis="y", labelcolor=color_soc)
    ax_nrg.set_ylim(0, 105)
    
    ax_margin = ax_nrg.twinx()
    color_margin = "tab:purple"
    ax_margin.set_ylabel("Certified Return Margin (Wh)", color=color_margin)
    line2 = ax_margin.plot(times, margin_wh, color=color_margin, lw=2, ls="-.", label="Return Margin (Wh)")
    ax_margin.axhline(0.0, color="red", ls=":", label="Point of No Return (0 Wh)")
    ax_margin.tick_params(axis="y", labelcolor=color_margin)
    
    lines = line1 + line2
    labels_nrg = [l.get_label() for l in lines]
    ax_nrg.legend(lines, labels_nrg, fontsize=8, loc="center left")
    ax_nrg.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    
    return output_path


def plot_side_by_side_comparison(
    log_proposed: SimulationLog,
    log_baseline: SimulationLog,
    output_path: str = "results/s1_side_by_side_comparison.png",
) -> str:
    """Generate direct visual comparison between baseline and proposed planners."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    fig.suptitle(f"Planner Benchmark Comparison — {log_proposed.scenario_name}", fontsize=14, fontweight="bold")

    for ax, log, title in [
        (axes[0], log_baseline, "Conventional Planner (Fixed Safety Margin, Unaware)"),
        (axes[1], log_proposed, "Proposed Planner (Health-Conditioned, Return-Certified)"),
    ]:
        ax.set_title(title, fontsize=11, fontweight="semibold")
        ax.plot(log.auv_x, log.auv_y, "b-", lw=2, label="AUV Trajectory")
        ax.plot(log.auv_x[0], log.auv_y[0], "go", markersize=8, label="Start")
        ax.plot(log.config.dock_x, log.config.dock_y, "ms", markersize=10, label="Dock")
        
        # Static structures
        for sx, sy, srad, stype in log.config.structures:
            circ = plt.Circle((sx, sy), srad, color="gray", alpha=0.4)
            ax.add_patch(circ)
            ax.text(sx, sy, stype, fontsize=8, ha="center")

        # Obstacle
        if log.obstacles_positions:
            obs_ids = list(log.obstacles_positions[0].keys())
            for oid in obs_ids:
                obs_traj = np.array([step[oid] for step in log.obstacles_positions])
                ax.plot(obs_traj[:, 0], obs_traj[:, 1], "r--", lw=1.5, label=f"Crossing {oid}")
                ax.plot(obs_traj[-1, 0], obs_traj[-1, 1], "ro", markersize=6)

        # Highlight collision or successful return
        col = log.metrics.collision_occurred
        status_txt = "COLLISION DETECTED" if col else "SAFE DOCK RETURN"
        txt_color = "red" if col else "green"
        ax.text(0.05, 0.92, status_txt, transform=ax.transAxes, fontsize=12, fontweight="bold", color=txt_color,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=txt_color, lw=1.5))
        
        info_txt = f"Min Clearance: {log.metrics.min_clearance_m:.2f} m\nEnergy Used: {log.metrics.total_energy_used_wh:.1f} Wh\nDock Success: {log.metrics.dock_return_success}"
        ax.text(0.05, 0.75, info_txt, transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="gray", alpha=0.9))

        ax.set_xlabel("X (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    axes[0].set_ylabel("Y (m)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    
    return output_path


def plot_batch_metrics_distributions(df: pd.DataFrame, output_dir: str = "results") -> list[str]:
    """Generate publication-quality statistical figures from batch benchmark data."""
    os.makedirs(output_dir, exist_ok=True)
    generated = []

    # Clean scenario names for concise plotting
    df_plot = df.copy()
    df_plot["scenario_short"] = df_plot["scenario"].apply(lambda s: s.split(" ")[0] if " " in str(s) else str(s))
    
    methods_order = ["proposed", "b4_fixed_margin", "b6_no_certificate", "b2_unaware_energy", "conventional", "b5_no_probing"]
    methods_present = [m for m in methods_order if m in df_plot["method"].unique()]

    # --------------------------------------------------------------------------
    # Figure 1: Minimum Clearance Distribution by Scenario & Method
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5))
    scenarios = df_plot["scenario_short"].unique()
    x = np.arange(len(scenarios))
    n_meth = len(methods_present)
    width = 0.8 / max(n_meth, 1)

    colors = {
        "proposed": "#10b981",          # Emerald Green
        "b4_fixed_margin": "#f59e0b",   # Amber
        "b6_no_certificate": "#ef4444", # Red
        "b2_unaware_energy": "#8b5cf6", # Purple
        "conventional": "#6b7280",      # Slate Grey
        "b5_no_probing": "#06b6d4",     # Cyan
    }

    for i, meth in enumerate(methods_present):
        m_df = df_plot[df_plot["method"] == meth]
        means = []
        stds = []
        for scn in scenarios:
            sub = m_df[m_df["scenario_short"] == scn]["min_clearance_m"]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std() if len(sub) > 1 else 0.0)
            
        offset = (i - (n_meth - 1) / 2.0) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=meth, color=colors.get(meth, "#3b82f6"), alpha=0.85)

    ax.axhline(0.40, color="#dc2626", linestyle="--", lw=1.5, label="Near-Miss Boundary (0.4 m)")
    ax.axhline(0.0, color="#991b1b", linestyle="-", lw=1.5, label="Collision Boundary (0.0 m)")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontweight="bold")
    ax.set_ylabel("Minimum Clearance (m)", fontsize=11)
    ax.set_title("Minimum Dynamic Obstacle Clearance across Methods & Scenarios (Mean ± 1 SD)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(output_dir, "clearance_distribution.png")
    plt.savefig(p1, dpi=200)
    plt.close()
    generated.append(p1)

    # --------------------------------------------------------------------------
    # Figure 2: Docking Energy Margin Distribution
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, meth in enumerate(methods_present):
        m_df = df_plot[df_plot["method"] == meth]
        means = []
        stds = []
        for scn in scenarios:
            sub = m_df[m_df["scenario_short"] == scn]["margin_dock_wh"]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std() if len(sub) > 1 else 0.0)
            
        offset = (i - (n_meth - 1) / 2.0) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=meth, color=colors.get(meth, "#3b82f6"), alpha=0.85)

    ax.axhline(0.0, color="#dc2626", linestyle="--", lw=1.5, label="Exhaustion Threshold (0 Wh)")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontweight="bold")
    ax.set_ylabel("Docking Energy Margin (Wh)", fontsize=11)
    ax.set_title("Remaining Battery Energy Margin at Docking (Mean ± 1 SD)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = os.path.join(output_dir, "docking_energy_margins.png")
    plt.savefig(p2, dpi=200)
    plt.close()
    generated.append(p2)

    # --------------------------------------------------------------------------
    # Figure 3: Dock Return Success and Collision Rates
    # --------------------------------------------------------------------------
    fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(14, 5))
    
    meth_succ = [df_plot[df_plot["method"] == m]["dock_success"].mean() * 100.0 for m in methods_present]
    meth_coll = [df_plot[df_plot["method"] == m]["collision"].mean() * 100.0 for m in methods_present]
    bar_cols = [colors.get(m, "#3b82f6") for m in methods_present]

    ax_s.bar(methods_present, meth_succ, color=bar_cols, alpha=0.85)
    ax_s.set_ylabel("Dock Return Success Rate (%)", fontsize=11)
    ax_s.set_title("Overall Dock Return Success Rate by Method", fontsize=12, fontweight="bold")
    ax_s.set_ylim([0, 105])
    ax_s.grid(True, axis="y", alpha=0.3)
    for p in ax_s.patches:
        ax_s.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 1.5), ha='center', fontsize=9)

    ax_c.bar(methods_present, meth_coll, color="#ef4444", alpha=0.85)
    ax_c.set_ylabel("Collision Rate (%)", fontsize=11)
    ax_c.set_title("Overall Collision Rate by Method", fontsize=12, fontweight="bold")
    ax_c.set_ylim([0, max(max(meth_coll) * 1.25, 20.0)])
    ax_c.grid(True, axis="y", alpha=0.3)
    for p in ax_c.patches:
        ax_c.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 0.8), ha='center', fontsize=9)

    plt.tight_layout()
    p3 = os.path.join(output_dir, "success_and_collision_rates.png")
    plt.savefig(p3, dpi=200)
    plt.close()
    generated.append(p3)

    # --------------------------------------------------------------------------
    # Figure 4: MPC Replan Latency Distribution
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    lat_data = [df_plot[df_plot["method"] == m]["mean_latency_ms"].dropna().values for m in methods_present]
    ax.boxplot(lat_data, labels=methods_present, patch_artist=True, boxprops=dict(facecolor="#38bdf8", alpha=0.7))
    ax.axhline(500.0, color="#dc2626", linestyle="--", label="Replanning Deadline (500 ms)")
    ax.set_ylabel("Mean Replan Latency (ms)", fontsize=11)
    ax.set_title("CasADi IPOPT Solver Latency Distribution by Method", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    p4 = os.path.join(output_dir, "solver_latency_distribution.png")
    plt.savefig(p4, dpi=200)
    plt.close()
    generated.append(p4)

    return generated
