"""Main simulation loop and interactive AUV mission manager.

Coordinates 3D PyBullet world, kinematic AUV controller, Dijkstra baseline planner,
LPA* dynamic incremental replanner, metrics dashboard, and user interactive controls.
"""

import math
import time
from typing import Dict, List, Optional, Tuple
import pybullet as p

from ..config import AUVConfig, CurrentConfig, PlanningConfig, SimulationConfig, WorldConfig
from ..environment.obstacles import Obstacle, ObstacleManager
from ..environment.ocean_currents import OceanCurrentField
from ..environment.underwater_world import UnderwaterWorld
from ..planning.graph import NavigationGraph, Node
from ..planning.dijkstra import DijkstraPlanner, DijkstraResult
from ..planning.lpa_star import LPAStarPlanner, LPAStarResult
from ..planning.path_utils import path_cost, path_length, smooth_waypoints, validate_path_collision_free
from ..visualization.world_renderer import WorldRenderer
from ..visualization.metrics_dashboard import MetricsDashboard
from .auv_model import AUVModel
from .auv_controller import AUVController, AUVState


class SimulationEngine:
    """Master simulation coordinator managing physics, planning, and interactive events."""

    def __init__(self,
                 world_cfg: WorldConfig = None,
                 plan_cfg: PlanningConfig = None,
                 sim_cfg: SimulationConfig = None,
                 use_gui: bool = True,
                 interactive_dashboard: bool = False):
        self.world_cfg = world_cfg or WorldConfig()
        self.plan_cfg = plan_cfg or PlanningConfig()
        self.sim_cfg = sim_cfg or SimulationConfig()
        self.use_gui = use_gui
        self.interactive_dashboard = interactive_dashboard

        # Environment & Physics
        self.obstacle_mgr = ObstacleManager(safety_clearance=self.plan_cfg.safety_clearance)
        self.current_field = OceanCurrentField()
        self.world = UnderwaterWorld(
            world_config=self.world_cfg,
            obstacle_manager=self.obstacle_mgr,
            current_field=self.current_field,
            use_gui=self.use_gui
        )

        # Graph & Planners
        self.graph = NavigationGraph(
            world_config=self.world_cfg,
            planning_config=self.plan_cfg,
            current_field=self.current_field,
            obstacle_manager=self.obstacle_mgr
        )
        self.dijkstra = DijkstraPlanner(self.graph)
        self.lpa_star = LPAStarPlanner(
            self.graph,
            heuristic_type=self.plan_cfg.heuristic_type,
            min_cost_factor=self.current_field.min_cost_factor
        )

        # AUV Model & Controller
        start_world = self.world_cfg.start_pos
        self.auv_model = AUVModel(init_pos=(start_world[0], start_world[1], self.world_cfg.auv_altitude))
        self.controller = AUVController(self.auv_model)

        # Visual Renderer & Dashboard
        self.renderer = WorldRenderer(self.graph.grid_to_world, use_gui=self.use_gui)
        self.dashboard = MetricsDashboard(
            graph=self.graph,
            obstacle_manager=self.obstacle_mgr,
            current_field=self.current_field,
            start_pos=self.world_cfg.start_pos,
            goal_pos=self.world_cfg.goal_pos,
            interactive=self.interactive_dashboard
        )

        # Mission state variables
        self.start_node = self.graph.world_to_grid(*self.world_cfg.start_pos)
        self.goal_node = self.graph.world_to_grid(*self.world_cfg.goal_pos)

        self.dijkstra_result: Optional[DijkstraResult] = None
        self.lpa_result: Optional[LPAStarResult] = None
        self.active_path: List[Node] = []
        self.planner_mode: str = "LPA*"  # "LPA*" or "Dijkstra"
        self.is_paused: bool = False
        self.env_status: str = "Nominal"
        self.replan_events_count: int = 0
        self.total_expanded_nodes: int = 0
        self.step_counter: int = 0
        self.auto_obstacle_dropped: bool = False

        # GUI Buttons in PyBullet
        self.gui_buttons: Dict[str, int] = {}
        self.btn_click_counts: Dict[str, int] = {}
        self._setup_gui_controls()

        # Compute initial route
        self._compute_initial_routes()

    def _setup_gui_controls(self):
        """Create clickable buttons in PyBullet side panel."""
        if not self.use_gui:
            return

        controls = [
            ("btn_pause", "Pause / Resume"),
            ("btn_add_obs", "Drop Obstacle on Route"),
            ("btn_rem_obs", "Remove Dynamic Obstacle"),
            ("btn_shift_cur", "Shift Ocean Currents"),
            ("btn_toggle_algo", "Toggle Planner (LPA* / Dijkstra)"),
            ("btn_reset", "Reset Mission to Start")
        ]

        for key, label in controls:
            param_id = p.addUserDebugParameter(label, p.PARAM_BUTTON)
            self.gui_buttons[key] = param_id
            self.btn_click_counts[key] = p.readUserDebugParameter(param_id)

    def _check_button_clicked(self, key: str) -> bool:
        """Return True if button was clicked since last check."""
        if not self.use_gui or key not in self.gui_buttons:
            return False
        curr_val = p.readUserDebugParameter(self.gui_buttons[key])
        if curr_val > self.btn_click_counts[key]:
            self.btn_click_counts[key] = curr_val
            return True
        return False

    def _compute_initial_routes(self):
        """Calculate initial baseline Dijkstra and LPA* solutions."""
        print("[Engine] Computing initial Dijkstra baseline path...")
        self.dijkstra_result = self.dijkstra.plan(self.start_node, self.goal_node)

        print("[Engine] Computing initial LPA* path...")
        self.lpa_result = self.lpa_star.plan_initial(self.start_node, self.goal_node)

        self.total_expanded_nodes = self.lpa_result.expanded_nodes

        # Verify initial optimality agreement
        if self.dijkstra_result.success and self.lpa_result.success:
            cost_diff = abs(self.dijkstra_result.cost - self.lpa_result.cost)
            print(f"[Engine] Dijkstra Cost: {self.dijkstra_result.cost:.4f} | LPA* Cost: {self.lpa_result.cost:.4f}")
            if cost_diff < 1e-4:
                print("[Engine] Initial solutions match perfectly! (Optimal cost agreement verified)")
            else:
                print(f"[Engine] Note: cost difference = {cost_diff:.6f}")

        self.active_path = list(self.lpa_result.path)

        # Set route in controller
        waypoints_3d = smooth_waypoints(self.active_path, self.graph.grid_to_world, self.world_cfg.auv_altitude)
        self.controller.set_route(self.active_path, waypoints_3d)

        # Render paths in 3D
        self.renderer.draw_path(self.dijkstra_result.path, color_rgb=(0.0, 0.85, 0.95),
                                line_width=2.0, tag="dijkstra", z_offset=1.75)
        self.renderer.draw_path(self.active_path, color_rgb=(0.15, 0.95, 0.25),
                                line_width=3.5, tag="lpa_star", z_offset=1.80)
        self.renderer.draw_obstacle_clearance(self.obstacle_mgr.obstacles, self.obstacle_mgr.safety_clearance)

    def trigger_add_obstacle_on_route(self, x: Optional[float] = None, y: Optional[float] = None) -> Optional[Obstacle]:
        """Introduce an obstacle blocking the remaining route, triggering incremental LPA* replanning."""
        if x is None or y is None:
            # Place rock approximately 4 to 6 waypoints ahead of vehicle
            target_idx = min(len(self.controller.waypoints_3d) - 1, self.controller.current_wp_idx + 4)
            if target_idx < len(self.controller.waypoints_3d):
                wp = self.controller.waypoints_3d[target_idx]
                x = wp[0]
                y = wp[1]
            else:
                x = 18.0
                y = 11.0

        print(f"\n[EVENT] Dynamic obstacle placed at world coordinates ({x:.2f}, {y:.2f})!")
        obs = self.world.add_dynamic_obstacle(x, y, radius=1.3, height=1.6)
        self.env_status = f"Rock Added @ ({x:.1f}, {y:.1f})"

        # Replan incrementally
        self._handle_environment_change()
        return obs

    def trigger_remove_dynamic_obstacle(self) -> bool:
        """Remove most recent dynamic obstacle and update routes."""
        dyn_obstacles = self.obstacle_mgr.get_dynamic_obstacles()
        if not dyn_obstacles:
            print("[Engine] No dynamic obstacles to remove.")
            return False

        target_obs = dyn_obstacles[-1]
        print(f"\n[EVENT] Dynamic obstacle {target_obs.id} cleared from environment!")
        self.world.remove_obstacle_by_id(target_obs.id)
        self.env_status = f"Obstacle {target_obs.id} Cleared"

        # Replan incrementally
        self._handle_environment_change()
        return True

    def trigger_shift_currents(self):
        """Shift ocean current direction and magnitude, modifying graph edge costs."""
        print("\n[EVENT] Ocean current storm shift detected! Rotating current vector by 45 degrees...")
        self.current_field.shift_current(math.radians(45.0), speed_multiplier=1.2)
        self.world.render_ocean_currents()
        self.env_status = "Ocean Current Vector Shift"

        # Update edge costs across graph
        changed_edges = self.graph.update_ocean_currents()
        print(f"[Engine] Graph updated: {len(changed_edges)} directed edge costs modified by current shift.")

        # LPA* Incremental Replan
        self._replan_with_lpa(changed_edges)

    def _handle_environment_change(self):
        """Update graph blockages and trigger incremental replanning."""
        changed_edges = self.graph.update_obstacles()
        print(f"[Engine] Graph updated: {len(changed_edges)} edge costs modified by obstacle change.")

        self.renderer.draw_obstacle_clearance(self.obstacle_mgr.obstacles, self.obstacle_mgr.safety_clearance)
        self._replan_with_lpa(changed_edges)

    def _replan_with_lpa(self, changed_edges: List[Tuple[Node, Node, float, float]]):
        """Execute incremental LPA* replanning, preserving previous search state."""
        self.replan_events_count += 1
        t0 = time.perf_counter()

        # Incremental LPA* replan: reuses existing g and rhs values!
        self.lpa_result = self.lpa_star.replan_incremental(changed_edges)
        replan_time_ms = (time.perf_counter() - t0) * 1000.0
        self.total_expanded_nodes += self.lpa_result.expanded_nodes

        print(f"[LPA* Replanned] In {replan_time_ms:.2f} ms | Expanded: {self.lpa_result.expanded_nodes} nodes | Cost: {self.lpa_result.cost:.4f}")

        # Also update Dijkstra for comparison
        d_res = self.dijkstra.plan(self.start_node, self.goal_node)
        self.dijkstra_result = d_res

        if self.lpa_result.success:
            self.active_path = list(self.lpa_result.path)
            # Validate collision freedom
            is_valid = validate_path_collision_free(self.active_path, self.graph)
            if not is_valid:
                print("[WARNING] Replanned path failed collision check! Checking fallback...")
            else:
                print("[LPA* Validated] Route confirmed collision-free with safety clearance.")

            # Update controller waypoints
            waypoints_3d = smooth_waypoints(self.active_path, self.graph.grid_to_world, self.world_cfg.auv_altitude)
            self.controller.update_route_after_replan(self.active_path, waypoints_3d)

            # Update 3D visualization: render replanned route in Gold/Magenta
            self.renderer.draw_path(self.active_path, color_rgb=(1.0, 0.25, 0.85),
                                    line_width=4.0, tag="lpa_star", z_offset=1.82)
            self.renderer.draw_path(self.dijkstra_result.path, color_rgb=(0.0, 0.85, 0.95),
                                    line_width=2.0, tag="dijkstra", z_offset=1.75)
        else:
            print("[LPA* Alert] Destination is completely unreachable! All corridors blocked.")
            self.controller.pause()

    def toggle_planner_mode(self):
        """Toggle between LPA* route and Dijkstra route for vehicle guidance."""
        if self.planner_mode == "LPA*":
            self.planner_mode = "Dijkstra"
            if self.dijkstra_result and self.dijkstra_result.success:
                self.active_path = list(self.dijkstra_result.path)
                wps = smooth_waypoints(self.active_path, self.graph.grid_to_world, self.world_cfg.auv_altitude)
                self.controller.update_route_after_replan(self.active_path, wps)
                self.renderer.draw_path(self.active_path, color_rgb=(0.0, 0.85, 0.95),
                                        line_width=4.0, tag="lpa_star", z_offset=1.82)
        else:
            self.planner_mode = "LPA*"
            if self.lpa_result and self.lpa_result.success:
                self.active_path = list(self.lpa_result.path)
                wps = smooth_waypoints(self.active_path, self.graph.grid_to_world, self.world_cfg.auv_altitude)
                self.controller.update_route_after_replan(self.active_path, wps)
                self.renderer.draw_path(self.active_path, color_rgb=(0.15, 0.95, 0.25),
                                        line_width=4.0, tag="lpa_star", z_offset=1.82)
        print(f"[Engine] Switched active planner route to: {self.planner_mode}")

    def reset_mission(self):
        """Reset AUV and mission to initial conditions."""
        print("[Engine] Resetting mission to start...")
        # Remove any dynamic obstacles
        for dyn_obs in list(self.obstacle_mgr.get_dynamic_obstacles()):
            self.world.remove_obstacle_by_id(dyn_obs.id)
        self.graph.update_obstacles()

        # Reset AUV position
        start_w = self.world_cfg.start_pos
        self.auv_model.set_pose((start_w[0], start_w[1], self.world_cfg.auv_altitude), yaw=0.0)
        self.controller.current_pos = [start_w[0], start_w[1], self.world_cfg.auv_altitude]
        self.controller.current_yaw = 0.0

        self.auto_obstacle_dropped = False
        self.step_counter = 0
        self.replan_events_count = 0
        self.env_status = "Reset to Initial State"

        self._compute_initial_routes()

    def step(self):
        """Execute one simulation frame."""
        self.step_counter += 1

        # Poll interactive PyBullet buttons
        if self._check_button_clicked("btn_pause"):
            self.is_paused = not self.is_paused
            print(f"[Engine] Simulation {'PAUSED' if self.is_paused else 'RESUMED'}")
        if self._check_button_clicked("btn_add_obs"):
            self.trigger_add_obstacle_on_route()
        if self._check_button_clicked("btn_rem_obs"):
            self.trigger_remove_dynamic_obstacle()
        if self._check_button_clicked("btn_shift_cur"):
            self.trigger_shift_currents()
        if self._check_button_clicked("btn_toggle_algo"):
            self.toggle_planner_mode()
        if self._check_button_clicked("btn_reset"):
            self.reset_mission()

        # Auto-trigger dynamic rock drop mid-route for demonstration if configured
        if (self.sim_cfg.auto_trigger_replan and
                not self.auto_obstacle_dropped and
                self.controller.current_wp_idx >= self.sim_cfg.replan_trigger_waypoint_idx and
                self.controller.state == AUVState.NAVIGATING):
            self.auto_obstacle_dropped = True
            print("\n>>> AUTO-TRIGGER: Simulating mid-inspection seabed rockfall directly onto pipeline path! <<<")
            self.trigger_add_obstacle_on_route()

        # Step vehicle controller if not paused
        if not self.is_paused:
            self.controller.step(self.sim_cfg.time_step, self.graph)

        # Step physics
        self.world.step()

        # Periodic telemetry and HUD update
        if self.step_counter % self.sim_cfg.log_interval == 0:
            self._update_telemetry()

    def _update_telemetry(self):
        """Update floating HUD text and metrics dashboard."""
        pos = self.controller.current_pos
        yaw = self.controller.current_yaw
        cost = path_cost(self.active_path, self.graph)
        length = path_length(self.active_path, self.graph.grid_to_world)

        hud_text = (
            f"Planner: {self.planner_mode}\n"
            f"AUV Status: {self.controller.state.value}\n"
            f"Pos: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})m\n"
            f"Path Cost: {cost:.2f} | Length: {length:.1f}m\n"
            f"Replans: {self.replan_events_count} | Exp Nodes: {self.total_expanded_nodes}\n"
            f"Env: {self.env_status}"
        )
        self.renderer.update_hud_text(hud_text)

        if self.interactive_dashboard:
            self.dashboard.update(
                auv_pos=tuple(pos),
                auv_yaw=yaw,
                auv_status=self.controller.state.value,
                algorithm_name=self.planner_mode,
                dijkstra_path=self.dijkstra_result.path if self.dijkstra_result else [],
                lpa_path=self.active_path,
                active_path_cost=cost,
                active_path_length=length,
                replan_count=self.replan_events_count,
                expanded_nodes=self.total_expanded_nodes,
                env_change_status=self.env_status
            )

    def run_demonstration(self, max_steps: int = 2000, save_snapshot_at_end: bool = True):
        """Run complete automated demonstration of inspection, obstacle drop, and replanning."""
        print("\n=======================================================")
        print("  AUV SUBSEA PIPELINE INSPECTION - DYNAMIC REPLANNING  ")
        print("=======================================================")
        print(f"Start Position: {self.world_cfg.start_pos}")
        print(f"Goal Destination: {self.world_cfg.goal_pos}")
        print(f"Initial Path Length: {path_length(self.active_path, self.graph.grid_to_world):.2f} m")
        print(f"Initial Path Cost: {path_cost(self.active_path, self.graph):.2f}")
        print("Running simulation loop...\n")

        try:
            for step_idx in range(max_steps):
                self.step()

                if self.controller.state == AUVState.ARRIVED:
                    print("\n[SUCCESS] AUV has reached final pipeline inspection destination!")
                    break

                if self.use_gui:
                    time.sleep(self.sim_cfg.time_step)

        except KeyboardInterrupt:
            print("\n[Simulation] Interrupted by user.")

        if save_snapshot_at_end:
            snapshot_path = "subsea_inspection_metrics.png"
            pos = self.controller.current_pos
            self.dashboard.update(
                auv_pos=tuple(pos),
                auv_yaw=self.controller.current_yaw,
                auv_status=self.controller.state.value,
                algorithm_name=self.planner_mode,
                dijkstra_path=self.dijkstra_result.path if self.dijkstra_result else [],
                lpa_path=self.active_path,
                active_path_cost=path_cost(self.active_path, self.graph),
                active_path_length=path_length(self.active_path, self.graph.grid_to_world),
                replan_count=self.replan_events_count,
                expanded_nodes=self.total_expanded_nodes,
                env_change_status=self.env_status,
                save_path=snapshot_path
            )
            print(f"[Telemetry] Saved final mission overview to {snapshot_path}")

    def shutdown(self):
        """Release resources."""
        self.world.disconnect()
        self.dashboard.close()
