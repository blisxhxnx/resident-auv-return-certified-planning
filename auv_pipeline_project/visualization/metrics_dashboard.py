"""Matplotlib scientific metrics dashboard and 2D inspection plan visualization."""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from ..planning.graph import NavigationGraph, Node
from ..environment.obstacles import ObstacleManager
from ..environment.ocean_currents import OceanCurrentField


class MetricsDashboard:
    """Generates 2D mission overviews and telemetry plots."""

    def __init__(self,
                 graph: NavigationGraph,
                 obstacle_manager: ObstacleManager,
                 current_field: OceanCurrentField,
                 start_pos: Tuple[float, float],
                 goal_pos: Tuple[float, float],
                 interactive: bool = False):
        self.graph = graph
        self.obstacle_mgr = obstacle_manager
        self.current_field = current_field
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.interactive = interactive

        self.fig: Optional[plt.Figure] = None
        self.ax_map: Optional[plt.Axes] = None
        self.ax_metrics: Optional[plt.Axes] = None

        if self.interactive:
            plt.ion()
            self._setup_figure()

    def _setup_figure(self):
        """Create the Matplotlib figure layout."""
        self.fig, (self.ax_map, self.ax_metrics) = plt.subplots(1, 2, figsize=(14, 6),
                                                                 gridspec_kw={'width_ratios': [1.8, 1.0]})
        self.fig.canvas.manager.set_window_title("AUV Subsea Inspection - Metrics & Mission Overview")

    def update(self,
               auv_pos: Tuple[float, float, float],
               auv_yaw: float,
               auv_status: str,
               algorithm_name: str,
               dijkstra_path: List[Node],
               lpa_path: List[Node],
               active_path_cost: float,
               active_path_length: float,
               replan_count: int,
               expanded_nodes: int,
               env_change_status: str = "Nominal",
               save_path: Optional[str] = None):
        """Render fresh frame of metrics and 2D subsea map."""
        if self.fig is None:
            self._setup_figure()

        self.ax_map.clear()
        self.ax_metrics.clear()

        # ---------------- 1. 2D Map View ----------------
        self.ax_map.set_facecolor('#0d1f2d')  # Deep ocean blue background
        self.ax_map.set_title("Subsea Pipeline Inspection Corridor (Top-Down View)", fontsize=12, fontweight='bold', color='white')
        self.ax_map.set_xlabel("East-West Distance X (m)", fontsize=10, color='white')
        self.ax_map.set_ylabel("North-South Distance Y (m)", fontsize=10, color='white')
        self.ax_map.tick_params(colors='white')
        self.ax_map.grid(True, linestyle='--', alpha=0.3, color='#457b9d')

        w_cfg = self.graph.world_cfg
        self.ax_map.set_xlim(w_cfg.x_min - 1.0, w_cfg.x_max + 1.0)
        self.ax_map.set_ylim(w_cfg.y_min - 1.0, w_cfg.y_max + 1.0)

        # Draw Ocean Current Quiver
        q_pts, q_vecs = self.current_field.sample_grid_vectors(
            (w_cfg.x_min, w_cfg.x_max), (w_cfg.y_min, w_cfg.y_max), step=4.0
        )
        if q_pts:
            qx = [p[0] for p in q_pts]
            qy = [p[1] for p in q_pts]
            qu = [v[0] for v in q_vecs]
            qv = [v[1] for v in q_vecs]
            self.ax_map.quiver(qx, qy, qu, qv, color='#00b4d8', alpha=0.35, scale=20, width=0.003, label="Current Field")

        # Draw Subsea Pipeline
        pipe_pts = np.array(w_cfg.pipeline_waypoints)
        self.ax_map.plot(pipe_pts[:, 0], pipe_pts[:, 1], color='#f77f00', linewidth=4.0,
                         solid_capstyle='round', label="Subsea Pipeline", zorder=3)
        self.ax_map.scatter(pipe_pts[:, 0], pipe_pts[:, 1], color='#d62828', s=40, zorder=4)

        # Draw Obstacles and Safety Clearance Halos
        for obs in self.obstacle_mgr.obstacles:
            # Safety clearance circle
            eff_r = obs.radius + self.obstacle_mgr.safety_clearance
            clearance_circle = patches.Circle(
                (obs.x, obs.y), eff_r, edgecolor='#e63946' if obs.is_dynamic else '#a8dadc',
                facecolor='#e63946' if obs.is_dynamic else '#457b9d',
                alpha=0.18, linestyle=':', linewidth=1.5, zorder=2
            )
            self.ax_map.add_patch(clearance_circle)

            # Physical obstacle body
            obs_circle = patches.Circle(
                (obs.x, obs.y), obs.radius,
                facecolor='#e63946' if obs.is_dynamic else '#6c757d',
                edgecolor='white', linewidth=1.0, zorder=5
            )
            self.ax_map.add_patch(obs_circle)

        # Draw Baseline Dijkstra Path (Cyan dashed)
        if dijkstra_path and len(dijkstra_path) > 1:
            d_world = [self.graph.grid_to_world(n) for n in dijkstra_path]
            dxs, dys = zip(*d_world)
            self.ax_map.plot(dxs, dys, color='#48cae4', linestyle='--', linewidth=2.0,
                             label="Dijkstra Baseline Path", zorder=6)

        # Draw Active LPA* Path (Vivid Lime green)
        if lpa_path and len(lpa_path) > 1:
            l_world = [self.graph.grid_to_world(n) for n in lpa_path]
            lxs, lys = zip(*l_world)
            self.ax_map.plot(lxs, lys, color='#38b000', linestyle='-', linewidth=2.5,
                             label="Active LPA* Route", zorder=7)

        # Mission Start & Destination Markers
        self.ax_map.scatter([self.start_pos[0]], [self.start_pos[1]], color='#52b788', s=140,
                            marker='*', edgecolor='white', linewidth=1.5, label="Source Start", zorder=8)
        self.ax_map.scatter([self.goal_pos[0]], [self.goal_pos[1]], color='#e63946', s=140,
                            marker='X', edgecolor='white', linewidth=1.5, label="Destination Goal", zorder=8)

        # AUV Position & Heading
        self.ax_map.scatter([auv_pos[0]], [auv_pos[1]], color='#ffd166', s=100,
                            edgecolor='black', linewidth=1.5, label="AUV Position", zorder=9)
        arrow_len = 1.6
        hx = auv_pos[0] + arrow_len * np.cos(auv_yaw)
        hy = auv_pos[1] + arrow_len * np.sin(auv_yaw)
        self.ax_map.annotate("", xy=(hx, hy), xytext=(auv_pos[0], auv_pos[1]),
                             arrowprops=dict(arrowstyle="->", color='#ffd166', lw=2), zorder=9)

        self.ax_map.legend(loc='upper left', fontsize=8, facecolor='#1d3557', edgecolor='white', labelcolor='white')

        # ---------------- 2. Metrics & Telemetry View ----------------
        self.ax_metrics.set_facecolor('#14213d')
        self.ax_metrics.set_title("Simulation Diagnostics & Metrics", fontsize=12, fontweight='bold', color='white')
        self.ax_metrics.axis('off')

        curr_u, curr_v = self.current_field.get_velocity_at(auv_pos[0], auv_pos[1])
        curr_mag = np.hypot(curr_u, curr_v)

        metrics_items = [
            ("Planner Engine", algorithm_name),
            ("AUV Status", auv_status),
            ("Environment Status", env_change_status),
            ("AUV Coordinates", f"({auv_pos[0]:.2f}, {auv_pos[1]:.2f}, {auv_pos[2]:.2f}) m"),
            ("Heading Angle (Yaw)", f"{np.degrees(auv_yaw):.1f}°"),
            ("Path Traversal Cost", f"{active_path_cost:.3f}" if active_path_cost < 1e5 else "INF (Blocked)"),
            ("Path Distance Length", f"{active_path_length:.2f} m"),
            ("Active Obstacles", f"{len(self.obstacle_mgr.obstacles)} ({len(self.obstacle_mgr.get_dynamic_obstacles())} dyn)"),
            ("Replanning Events", f"{replan_count}"),
            ("Vertices Expanded", f"{expanded_nodes}"),
            ("Local Ocean Current", f"{curr_mag:.2f} m/s @ {np.degrees(np.arctan2(curr_v, curr_u)):.1f}°"),
            ("Safety Clearance", f"{self.obstacle_mgr.safety_clearance:.2f} m")
        ]

        y_pos = 0.92
        for key, val in metrics_items:
            self.ax_metrics.text(0.06, y_pos, f"{key}:", fontsize=10, fontweight='bold',
                                 color='#90e0ef', transform=self.ax_metrics.transAxes)
            self.ax_metrics.text(0.62, y_pos, str(val), fontsize=10,
                                 color='white', transform=self.ax_metrics.transAxes)
            y_pos -= 0.075

        self.fig.patch.set_facecolor('#0d1b2a')
        plt.tight_layout()

        if save_path:
            self.fig.savefig(save_path, dpi=150, facecolor=self.fig.get_facecolor())

        if self.interactive:
            plt.pause(0.001)

    def close(self):
        """Close figure window."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
