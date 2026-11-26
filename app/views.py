"""Interactive Plotly visualization builders for the Streamlit research dashboard."""

from __future__ import annotations
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from resident_auv.experiments.run_scenario import SimulationLog
from resident_auv.capability.wrench_set import compute_wrench_polytope
from resident_auv.sim.thrusters import ThrusterSystem


def create_world_map_figure(log: SimulationLog, step_idx: int) -> go.Figure:
    """Generate interactive 2D subsea world map at step index."""
    fig = go.Figure()
    
    t_curr = log.times[step_idx]
    auv_x_hist = log.auv_x[:step_idx + 1]
    auv_y_hist = log.auv_y[:step_idx + 1]
    curr_x = log.auv_x[step_idx]
    curr_y = log.auv_y[step_idx]
    curr_psi = log.auv_psi[step_idx]
    d_safe_curr = log.d_safe_history[step_idx]

    # 1. Start Node (Initial Deployment Point)
    start_x = getattr(log.config, "init_x", log.auv_x[0] if len(log.auv_x) > 0 else 2.0)
    start_y = getattr(log.config, "init_y", log.auv_y[0] if len(log.auv_y) > 0 else 2.0)
    fig.add_trace(go.Scatter(
        x=[start_x], y=[start_y],
        mode="markers+text",
        marker=dict(symbol="circle", size=15, color="#10b981", line=dict(color="#ffffff", width=2)),
        text=["START NODE"],
        textposition="top center",
        name="Start Node (Deployment)",
    ))

    # 2. Goal Node (Docking station)
    dock_x, dock_y = log.config.dock_x, log.config.dock_y
    fig.add_trace(go.Scatter(
        x=[dock_x], y=[dock_y],
        mode="markers+text",
        marker=dict(symbol="square", size=16, color="#00ffcc", line=dict(color="#ffffff", width=2)),
        text=["GOAL NODE (Dock)"],
        textposition="bottom center",
        name="Goal Node (Docking Station)",
    ))

    # 3. Intermediate Inspection Nodes (Waypoints)
    if log.config.waypoints:
        wps = np.array(log.config.waypoints)
        fig.add_trace(go.Scatter(
            x=wps[:, 0], y=wps[:, 1],
            mode="markers+text",
            marker=dict(symbol="diamond", size=13, color="#ffcc00", line=dict(color="#ffffff", width=1)),
            text=[f"NODE {i+1}" for i in range(len(wps))],
            textposition="top center",
            name="Inspection Nodes",
        ))

    # 3. Static structures
    for sx, sy, srad, stype in log.config.structures:
        theta_circ = np.linspace(0, 2 * np.pi, 30)
        cx = sx + srad * np.cos(theta_circ)
        cy = sy + srad * np.sin(theta_circ)
        fig.add_trace(go.Scatter(
            x=cx, y=cy,
            fill="toself",
            fillcolor="rgba(128, 128, 128, 0.4)",
            line=dict(color="#aaaaaa", width=1.5),
            name=f"Structure ({stype})",
            showlegend=False,
            hoverinfo="text",
            text=f"Static: {stype}",
        ))

    # 4. Dynamic obstacles at step_idx
    if log.obstacles_positions:
        step_obs = log.obstacles_positions[step_idx]
        for oid, pos in step_obs.items():
            # Obstacle footprint
            theta_c = np.linspace(0, 2 * np.pi, 25)
            ox = pos[0] + 1.5 * np.cos(theta_c)
            oy = pos[1] + 1.5 * np.sin(theta_c)
            fig.add_trace(go.Scatter(
                x=ox, y=oy,
                fill="toself",
                fillcolor="rgba(255, 68, 68, 0.5)",
                line=dict(color="#ff3333", width=2),
                name=f"Obstacle ({oid})",
                hoverinfo="text",
                text=f"Dynamic Obstacle: {oid}",
            ))

    # 5. AUV Past trajectory
    fig.add_trace(go.Scatter(
        x=auv_x_hist, y=auv_y_hist,
        mode="lines",
        line=dict(color="#00aaff", width=3),
        name="AUV Trajectory",
    ))

    # 6. Current Certified Return Path (Dashed Gold/Green line)
    if log.cert_latest_return_path and len(log.cert_latest_return_path) >= 2:
        ret_pts = np.array(log.cert_latest_return_path)
        fig.add_trace(go.Scatter(
            x=ret_pts[:, 0], y=ret_pts[:, 1],
            mode="lines+markers",
            line=dict(color="#2ecc71", width=2.5, dash="dash"),
            marker=dict(size=4),
            name="Certified Return Path",
        ))

    # 7. Adaptive d_safe boundary around AUV
    theta_c = np.linspace(0, 2 * np.pi, 40)
    dsafe_x = curr_x + d_safe_curr * np.cos(theta_c)
    dsafe_y = curr_y + d_safe_curr * np.sin(theta_c)
    fig.add_trace(go.Scatter(
        x=dsafe_x, y=dsafe_y,
        fill="toself",
        fillcolor="rgba(255, 170, 0, 0.15)",
        line=dict(color="#ffaa00", width=1.5, dash="dot"),
        name="Adaptive Safety Margin (d_safe)",
    ))

    # 8. Current AUV Marker with heading arrow
    fig.add_trace(go.Scatter(
        x=[curr_x], y=[curr_y],
        mode="markers",
        marker=dict(symbol="circle", size=14, color="#ffffff", line=dict(color="#0066ff", width=3)),
        name="AUV Current Pose",
    ))
    
    # Heading line
    arrow_len = 2.5
    fig.add_trace(go.Scatter(
        x=[curr_x, curr_x + arrow_len * np.cos(curr_psi)],
        y=[curr_y, curr_y + arrow_len * np.sin(curr_psi)],
        mode="lines",
        line=dict(color="#ffffff", width=3),
        showlegend=False,
    ))

    fig.update_layout(
        title=f"Subsea World Map — t = {t_curr:.1f} s | Mode: {log.planner_modes[step_idx]}",
        xaxis=dict(title="X East (m)", range=[-5, 60], gridcolor="#223344"),
        yaxis=dict(title="Y North (m)", range=[-10, 25], gridcolor="#223344", scaleanchor="x", scaleratio=1),
        template="plotly_dark",
        plot_bgcolor="#0c141f",
        paper_bgcolor="#0c141f",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
    )
    return fig


def create_thruster_health_figure(log: SimulationLog, step_idx: int) -> go.Figure:
    """Plotly line chart comparing ground-truth vs estimated health with confidence bands."""
    fig = go.Figure()
    times = np.array(log.times)
    true_th = np.array(log.true_health)
    est_th = np.array(log.estimated_health)
    p05_th = np.array(log.p05_health)
    p95_th = np.array(log.p95_health)

    colors = ["#3498db", "#e67e22", "#2ecc71", "#e74c3c"]
    fault_th = log.config.fault_thruster
    fault_th2 = getattr(log.config, "ambiguous_thruster_2", -1)
    is_faulted = log.config.fault_type != "none"
    names = [
        f"Thruster {i+1}" + (" (Fault)" if is_faulted and (i == fault_th or (log.config.fault_type == "ambiguous" and i == fault_th2)) else "")
        for i in range(4)
    ]

    for i in range(4):
        # Shaded 5th-95th percentile confidence ribbon
        fig.add_trace(go.Scatter(
            x=list(times) + list(times[::-1]),
            y=list(p95_th[:, i]) + list(p05_th[::-1, i]),
            fill="toself",
            fillcolor=f"rgba(100, 150, 255, 0.08)",
            line=dict(color="rgba(255,255,255,0)"),
            showlegend=False,
            hoverinfo="skip",
        ))
        # Ground truth (Simulator only)
        fig.add_trace(go.Scatter(
            x=times, y=true_th[:, i],
            mode="lines",
            line=dict(color=colors[i], dash="dot", width=1.5),
            name=f"{names[i]} True (Hidden)",
        ))
        # Posterior mean
        fig.add_trace(go.Scatter(
            x=times, y=est_th[:, i],
            mode="lines",
            line=dict(color=colors[i], width=2.5),
            name=f"{names[i]} Estimated",
        ))

    # Time cursor
    t_curr = log.times[step_idx]
    fig.add_vline(x=t_curr, line_width=2, line_dash="dash", line_color="#ffffff")

    fig.update_layout(
        title="Actuator Health: Particle Filter Posterior vs Ground Truth",
        xaxis=dict(title="Time (s)", gridcolor="#223344"),
        yaxis=dict(title="Effectiveness in [0, 1]", range=[0.0, 1.05], gridcolor="#223344"),
        template="plotly_dark",
        plot_bgcolor="#0c141f",
        paper_bgcolor="#0c141f",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=9)),
    )
    return fig


def create_capability_wrench_figure(log: SimulationLog, step_idx: int) -> go.Figure:
    """Plotly 2D achievable wrench polygon at current timestep."""
    fig = go.Figure()
    
    sys = ThrusterSystem()
    B = sys.allocation_matrix
    
    # Healthy nominal polytope
    poly_healthy = compute_wrench_polytope(B, np.ones(4), u_max=35.0)
    h_verts = np.vstack([poly_healthy.planar_hull_vertices, poly_healthy.planar_hull_vertices[0]])
    fig.add_trace(go.Scatter(
        x=h_verts[:, 0], y=h_verts[:, 1],
        mode="lines",
        line=dict(color="rgba(0, 255, 200, 0.5)", width=1.5, dash="dash"),
        fill="toself",
        fillcolor="rgba(0, 255, 200, 0.05)",
        name="Healthy Capability Set W(1.0)",
    ))

    # Current conservative capability from 5th-percentile health
    curr_th = np.array(log.p05_health[step_idx])
    poly_curr = compute_wrench_polytope(B, curr_th, u_max=35.0)
    c_verts = np.vstack([poly_curr.planar_hull_vertices, poly_curr.planar_hull_vertices[0]])
    fig.add_trace(go.Scatter(
        x=c_verts[:, 0], y=c_verts[:, 1],
        mode="lines+markers",
        line=dict(color="#ff9900", width=2.5),
        fill="toself",
        fillcolor="rgba(255, 153, 0, 0.2)",
        name="Conservative Envelope W(theta_0.05)",
    ))

    fig.update_layout(
        title=f"Achievable Planar Force Envelope — Area: {poly_curr.area_planar:.0f} N^2",
        xaxis=dict(title="Surge Force tau_X (N)", gridcolor="#223344"),
        yaxis=dict(title="Sway Force tau_Y (N)", gridcolor="#223344", scaleanchor="x", scaleratio=1),
        template="plotly_dark",
        plot_bgcolor="#0c141f",
        paper_bgcolor="#0c141f",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=9)),
    )
    return fig


def create_energy_certificate_figure(log: SimulationLog, step_idx: int) -> go.Figure:
    """Plotly chart showing battery SoC and certified return-feasibility margin."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    times = np.array(log.times)
    soc_pct = np.array(log.battery_soc) * 100.0
    margin_wh = np.array(log.cert_margin_wh)

    # Battery SoC
    fig.add_trace(
        go.Scatter(x=times, y=soc_pct, name="Battery State of Charge (%)", line=dict(color="#00ccff", width=2.5)),
        secondary_y=False,
    )

    # Certified Return Margin
    fig.add_trace(
        go.Scatter(x=times, y=margin_wh, name="Certified Return Margin (Wh)", line=dict(color="#a855f7", width=2.5, dash="dot")),
        secondary_y=True,
    )

    # Zero margin line (point of no return)
    fig.add_hline(y=0.0, line_dash="dash", line_color="#ff4444", secondary_y=True)

    t_curr = log.times[step_idx]
    fig.add_vline(x=t_curr, line_width=2, line_dash="dash", line_color="#ffffff")

    fig.update_layout(
        title="Energy Consumption & Return-Feasibility Margin",
        xaxis=dict(title="Time (s)", gridcolor="#223344"),
        template="plotly_dark",
        plot_bgcolor="#0c141f",
        paper_bgcolor="#0c141f",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=9)),
    )
    fig.update_yaxes(title_text="Battery SoC (%)", range=[0, 105], secondary_y=False, gridcolor="#223344")
    fig.update_yaxes(title_text="Return Margin (Wh)", secondary_y=True, gridcolor="#223344")
    return fig
