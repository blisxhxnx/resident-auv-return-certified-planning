"""Interactive live simulation viewer and video recorder for Resident AUV."""

from __future__ import annotations
import math
import os
import sys
import time
import numpy as np
import pygame
import cv2

from resident_auv.experiments.baselines import get_planner_for_method
from resident_auv.experiments.run_scenario import ScenarioRunner, SimulationLog
from resident_auv.sim.battery import BatteryConfig
from resident_auv.sim.currents import CurrentConfig
from resident_auv.sim.dynamics import AUVState
from resident_auv.sim.obstacles import DynamicObstacle, StaticStructure
from resident_auv.sim.world import SubseaWorld, SimulationConfig
from resident_auv.planning.mode_manager import PlannerMode


class LiveSimulationViewer:
    """High-fidelity subsea visualizer with live simulation stepping and video capture."""

    def __init__(
        self,
        scenario_yaml_path: str,
        method: str = "proposed",
        seed: int = 42,
        width: int = 1280,
        height: int = 800,
        headless: bool = False,
    ):
        self.scenario_yaml_path = scenario_yaml_path
        self.method = method
        self.seed = seed
        self.width = width
        self.height = height
        self.headless = headless

        # Layout geometry
        self.view_w = width - 380
        self.view_h = height
        self.hud_x = self.view_w
        self.hud_w = 380

        # Camera & Coordinate transform
        self.cam_x = 12.0
        self.cam_y = 2.0
        self.pixels_per_meter = 20.0
        self.camera_follow = True

        # Marine snow particles for subsea current flow visualization
        self.num_particles = 100
        self.particles = np.random.uniform(
            low=[-20.0, -25.0],
            high=[65.0, 25.0],
            size=(self.num_particles, 2),
        )

        # Thruster wake bubble particles
        self.wake_bubbles: list[dict] = []

        # Sonar sweep angle
        self.sonar_sweep_angle = 0.0

        # Execution state
        self.paused = False
        self.sim_speed = 1.0  # 1.0x, 2.0x, 5.0x
        self.mission_complete = False
        self.completion_reason = ""

        # Initialize simulation
        self._init_simulation()

        # Initialize Pygame
        if self.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"

        pygame.init()
        pygame.font.init()

        if not self.headless:
            pygame.display.set_caption(f"Resident AUV Safe Autonomy Simulator — [{self.method.upper()}]")
            self.screen = pygame.display.set_mode((self.width, self.height))
        else:
            self.screen = pygame.Surface((self.width, self.height))

        self.clock = pygame.time.Clock()

        # Typography
        self.font_title = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 20, bold=True)
        self.font_header = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 15, bold=True)
        self.font_body = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 12)
        self.font_bold = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 12, bold=True)
        self.font_mono = pygame.font.SysFont("Consolas, Courier, monospace", 11)
        self.font_badge = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 13, bold=True)

    def _init_simulation(self):
        """Build fresh world and planner instances from scenario config."""
        raw_data, cfg = ScenarioRunner.load_scenario_yaml(self.scenario_yaml_path)
        cfg.seed = self.seed
        self.raw_data = raw_data
        self.sim_cfg = cfg

        self.world = SubseaWorld(cfg)

        if "battery" in raw_data:
            b_data = raw_data["battery"]
            self.world.battery.config = BatteryConfig(
                capacity_wh=float(b_data.get("capacity_wh", 50.0)),
                initial_soc=float(b_data.get("initial_soc", 1.0)),
                reserve_fraction=float(b_data.get("reserve_fraction", 0.20)),
                p_hotel=float(b_data.get("p_hotel", 25.0)),
                k_thrust=float(b_data.get("k_thrust", 0.85)),
            )
            self.world.battery.reset()

        if "current" in raw_data:
            c_data = raw_data["current"]
            self.world.currents.config = CurrentConfig(
                v_base_x=float(c_data.get("v_base_x", 0.20)),
                v_base_y=float(c_data.get("v_base_y", 0.15)),
                gust_tau=float(c_data.get("gust_tau", 8.0)),
                gust_sigma=float(c_data.get("gust_sigma", 0.06)),
                seed=cfg.seed,
            )
            self.world.currents.set_base_current(
                float(c_data.get("v_base_x", 0.20)),
                float(c_data.get("v_base_y", 0.15)),
            )

        for obs_data in raw_data.get("dynamic_obstacles", []):
            self.world.obstacles.add_dynamic_obstacle(
                DynamicObstacle(
                    id=obs_data["id"],
                    radius=float(obs_data.get("radius", 1.5)),
                    x=float(obs_data.get("x", 20.0)),
                    y=float(obs_data.get("y", 0.0)),
                    vx=float(obs_data.get("vx", 0.0)),
                    vy=float(obs_data.get("vy", 0.4)),
                    motion_type=obs_data.get("motion_type", "constant_velocity"),
                    active_from=float(obs_data.get("active_from", 0.0)),
                    sin_amplitude=float(obs_data.get("sin_amplitude", 2.0)),
                    sin_period=float(obs_data.get("sin_period", 20.0)),
                )
            )

        self.planner = get_planner_for_method(
            method=self.method,
            dock_pos=(cfg.dock_x, cfg.dock_y),
            waypoints=cfg.waypoints,
            static_structures=self.world.obstacles.static_structures,
        )

        self.u_cmd = np.zeros(self.world.thrusters.num_thrusters)
        self.step_out = None
        self.min_clearance_recorded = float("inf")
        self.collision_detected = False
        self.near_misses_count = 0
        self.step_counter = 0
        self.log_record = SimulationLog(
            scenario_name=raw_data.get("name", "Scenario"),
            method_name=self.method,
            config=cfg,
        )
        self.mission_complete = False
        self.completion_reason = ""

    def world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Map world coordinates (meters) to screen pixel coordinates."""
        px = int(self.view_w / 2 + (x - self.cam_x) * self.pixels_per_meter)
        py = int(self.view_h / 2 - (y - self.cam_y) * self.pixels_per_meter)
        return px, py

    def screen_to_world(self, px: int, py: int) -> tuple[float, float]:
        """Map screen pixel coordinates to world coordinates (meters)."""
        x = (px - self.view_w / 2) / self.pixels_per_meter + self.cam_x
        y = -(py - self.view_h / 2) / self.pixels_per_meter + self.cam_y
        return x, y

    def step_simulation(self):
        """Execute one simulation and planning step."""
        if self.mission_complete:
            return

        dt = self.sim_cfg.dt
        t = self.world.current_time

        # 1. Physics update
        obs = self.world.step(self.u_cmd)

        # 2. Planning update
        self.step_out = self.planner.step(
            observations=obs,
            remaining_energy_j=self.world.battery.remaining_energy,
            reserve_energy_j=self.world.battery.reserve_energy,
            dt=dt,
        )
        self.u_cmd = self.step_out.commanded_u

        # 3. Collision check
        is_coll, _, clearance = self.world.obstacles.check_collision(
            self.world.state.x, self.world.state.y, self.world.dynamics.radius, current_time=t
        )
        if clearance < self.min_clearance_recorded:
            self.min_clearance_recorded = clearance
        if is_coll:
            self.collision_detected = True
        if clearance < 0.4:
            self.near_misses_count += 1

        # 4. Check mission termination
        dist_to_dock = math.hypot(self.world.state.x - self.sim_cfg.dock_x, self.world.state.y - self.sim_cfg.dock_y)
        speed = math.hypot(self.world.state.u, self.world.state.v)

        if dist_to_dock <= 1.2 and speed < 0.25 and t > 10.0:
            if self.world.battery.remaining_energy >= self.world.battery.reserve_energy:
                self.mission_complete = True
                self.completion_reason = "DOCKED SAFELY (ENERGY RESERVE PRESERVED)"
            else:
                self.mission_complete = True
                self.completion_reason = "DOCKED WITH DEPLETED RESERVE BATTERY"
        elif self.collision_detected:
            self.mission_complete = True
            self.completion_reason = f"COLLISION WITH OBSTACLE (Clearance: {clearance:.2f} m)"
        elif t >= self.sim_cfg.total_time:
            self.mission_complete = True
            self.completion_reason = "SIMULATION TIMEOUT REACHED"

        # Update camera if following
        if self.camera_follow:
            self.cam_x += (self.world.state.x - self.cam_x) * 0.08
            self.cam_y += (self.world.state.y - self.cam_y) * 0.08

        # Update marine snow particles
        cur = self.world.currents.get_current(self.world.state.x, self.world.state.y)
        self.particles[:, 0] += cur[0] * dt * 2.0
        self.particles[:, 1] += cur[1] * dt * 2.0
        # Wrap particles around camera bounds
        for p in self.particles:
            if p[0] < self.cam_x - 30.0:
                p[0] = self.cam_x + 30.0
            elif p[0] > self.cam_x + 30.0:
                p[0] = self.cam_x - 30.0
            if p[1] < self.cam_y - 25.0:
                p[1] = self.cam_y + 25.0
            elif p[1] > self.cam_y + 25.0:
                p[1] = self.cam_y - 25.0

        # Emit thruster wake bubbles
        self._emit_thruster_bubbles(dt)

        self.sonar_sweep_angle = (self.sonar_sweep_angle + 0.08) % (2.0 * math.pi)
        self.step_counter += 1

    def _emit_thruster_bubbles(self, dt: float):
        """Emit animated wake particles from firing thrusters."""
        st = self.world.state
        B_cos = math.cos(st.psi)
        B_sin = math.sin(st.psi)

        # Thruster mounting body offsets [lx, ly] (m)
        offsets = [
            [-0.45, -0.22],  # T1: Rear Port
            [-0.45,  0.22],  # T2: Rear Starboard
            [ 0.40, -0.20],  # T3: Bow Port
            [ 0.40,  0.20],  # T4: Bow Starboard
        ]

        for i, u_val in enumerate(self.u_cmd):
            thrust_ratio = abs(u_val) / 35.0
            if thrust_ratio > 0.10:
                lx, ly = offsets[i]
                # Body to world position of thruster nozzle
                tx = st.x + B_cos * lx - B_sin * ly
                ty = st.y + B_sin * lx + B_cos * ly

                # Discharge direction is opposite to thrust
                discharge_dir = st.psi + math.pi if u_val > 0 else st.psi
                health = float(self.world.thrusters.true_health[i])

                # Emit 1 to 2 bubbles per active thruster
                num_emit = 2 if thrust_ratio > 0.5 else 1
                for _ in range(num_emit):
                    speed = 0.8 + 1.2 * thrust_ratio
                    jitter = (np.random.rand() - 0.5) * 0.4
                    vx = math.cos(discharge_dir + jitter) * speed
                    vy = math.sin(discharge_dir + jitter) * speed

                    self.wake_bubbles.append({
                        "x": tx + (np.random.rand() - 0.5) * 0.1,
                        "y": ty + (np.random.rand() - 0.5) * 0.1,
                        "vx": vx,
                        "vy": vy,
                        "health": health,
                        "life": 1.0,
                        "decay": np.random.uniform(1.2, 2.5),
                        "size": np.random.uniform(2.0, 4.5),
                    })

        # Update existing bubbles
        updated_bubbles = []
        for b in self.wake_bubbles:
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
            b["life"] -= b["decay"] * dt
            if b["life"] > 0:
                updated_bubbles.append(b)
        self.wake_bubbles = updated_bubbles

    def render(self):
        """Draw complete frame: Subsea viewport + Telemetry HUD."""
        # 1. Fill base backgrounds
        self.screen.fill((8, 14, 23))

        # 2. Draw Subsea Viewport
        viewport_surface = pygame.Surface((self.view_w, self.view_h))
        self._draw_subsea_environment(viewport_surface)
        self._draw_seabed_infrastructure(viewport_surface)
        self._draw_docking_station(viewport_surface)
        self._draw_waypoints(viewport_surface)
        self._draw_return_certificate_path(viewport_surface)
        self._draw_mpc_trajectory(viewport_surface)
        self._draw_dynamic_obstacles(viewport_surface)
        self._draw_resident_auv(viewport_surface)
        self._draw_viewport_overlay(viewport_surface)

        self.screen.blit(viewport_surface, (0, 0))

        # 3. Draw Telemetry HUD
        hud_surface = pygame.Surface((self.hud_w, self.height))
        self._draw_hud(hud_surface)
        self.screen.blit(hud_surface, (self.hud_x, 0))

        # 4. Draw Mission Accomplished banner if complete
        if self.mission_complete:
            self._draw_completion_overlay()

        if not self.headless:
            pygame.display.flip()

    def _draw_subsea_environment(self, surf: pygame.Surface):
        """Draw deep ocean water gradient, coordinate grid, and drifting marine snow."""
        # Gradient background
        for y_pix in range(0, self.view_h, 8):
            ratio = y_pix / self.view_h
            r = int(6 + 8 * ratio)
            g = int(14 + 12 * ratio)
            b = int(24 + 18 * ratio)
            pygame.draw.rect(surf, (r, g, b), (0, y_pix, self.view_w, 8))

        # Grid lines (5m spacing)
        grid_spacing = 5.0
        min_x = math.floor((self.cam_x - self.view_w / (2 * self.pixels_per_meter)) / grid_spacing) * grid_spacing
        max_x = math.ceil((self.cam_x + self.view_w / (2 * self.pixels_per_meter)) / grid_spacing) * grid_spacing
        min_y = math.floor((self.cam_y - self.view_h / (2 * self.pixels_per_meter)) / grid_spacing) * grid_spacing
        max_y = math.ceil((self.cam_y + self.view_h / (2 * self.pixels_per_meter)) / grid_spacing) * grid_spacing

        cur_x = min_x
        while cur_x <= max_x:
            px, _ = self.world_to_screen(cur_x, 0)
            if 0 <= px < self.view_w:
                pygame.draw.line(surf, (18, 32, 48), (px, 0), (px, self.view_h), 1)
                txt = self.font_mono.render(f"{cur_x:.0f}m", True, (35, 60, 85))
                surf.blit(txt, (px + 3, self.view_h - 18))
            cur_x += grid_spacing

        cur_y = min_y
        while cur_y <= max_y:
            _, py = self.world_to_screen(0, cur_y)
            if 0 <= py < self.view_h:
                pygame.draw.line(surf, (18, 32, 48), (0, py), (self.view_w, py), 1)
                txt = self.font_mono.render(f"{cur_y:.0f}m", True, (35, 60, 85))
                surf.blit(txt, (6, py - 14))
            cur_y += grid_spacing

        # Marine snow particles
        for p in self.particles:
            px, py = self.world_to_screen(p[0], p[1])
            if 0 <= px < self.view_w and 0 <= py < self.view_h:
                pygame.draw.circle(surf, (60, 95, 125), (px, py), 1)

    def _draw_seabed_infrastructure(self, surf: pygame.Surface):
        """Draw pipeline corridors, static wellheads, and seabed structures."""
        # Static structures from world
        for struct in self.world.obstacles.static_structures:
            px, py = self.world_to_screen(struct.x, struct.y)
            rad = int(struct.radius * self.pixels_per_meter)
            # Outer hazard border
            pygame.draw.circle(surf, (180, 83, 9), (px, py), rad + 3, 2)
            # Metallic structure core
            pygame.draw.circle(surf, (40, 50, 60), (px, py), rad)
            # Cross lattice
            pygame.draw.line(surf, (80, 95, 110), (px - rad, py), (px + rad, py), 2)
            pygame.draw.line(surf, (80, 95, 110), (px, py - rad), (px, py + rad), 2)
            lbl = self.font_mono.render("WELLHEAD", True, (217, 119, 6))
            surf.blit(lbl, (px - lbl.get_width() // 2, py + rad + 4))

        # Pipeline corridor between waypoints
        wps = self.sim_cfg.waypoints
        if len(wps) >= 2:
            pts = [self.world_to_screen(w[0], w[1]) for w in wps]
            pygame.draw.lines(surf, (25, 45, 65), False, pts, 4)
            for pt in pts:
                pygame.draw.circle(surf, (45, 75, 105), pt, 5)

        # Start Node (Initial Deployment Point)
        sx0, sy0 = self.world_to_screen(self.sim_cfg.init_x, self.sim_cfg.init_y)
        pygame.draw.circle(surf, (16, 185, 129), (sx0, sy0), 6)
        pygame.draw.circle(surf, (255, 255, 255), (sx0, sy0), 7, 1)
        start_lbl = self.font_mono.render("START NODE", True, (110, 231, 183))
        surf.blit(start_lbl, (sx0 - start_lbl.get_width() // 2, sy0 - 22))

    def _draw_docking_station(self, surf: pygame.Surface):
        """Draw glowing subsea docking station, docking latch, and capture radius."""
        dx, dy = self.sim_cfg.dock_x, self.sim_cfg.dock_y
        px, py = self.world_to_screen(dx, dy)
        cap_rad = int(self.planner.config.dock_capture_radius * self.pixels_per_meter)

        # 1. Dock Capture Perimeter (Pulsing Cyan/Green)
        t_phase = (self.world.current_time * 3.0) % (2.0 * math.pi)
        pulse_alpha = int(140 + 70 * math.sin(t_phase))
        cap_surface = pygame.Surface((cap_rad * 2 + 8, cap_rad * 2 + 8), pygame.SRCALPHA)
        pygame.draw.circle(
            cap_surface,
            (16, 185, 129, pulse_alpha // 3),
            (cap_rad + 4, cap_rad + 4),
            cap_rad,
        )
        pygame.draw.circle(
            cap_surface,
            (16, 185, 129, pulse_alpha),
            (cap_rad + 4, cap_rad + 4),
            cap_rad,
            2,
        )
        surf.blit(cap_surface, (px - cap_rad - 4, py - cap_rad - 4))

        # 2. Docking Platform (Octagon/Hexagon Platform)
        plat_size = 22
        plat_rect = pygame.Rect(px - plat_size, py - plat_size, plat_size * 2, plat_size * 2)
        pygame.draw.rect(surf, (22, 35, 48), plat_rect, border_radius=4)
        pygame.draw.rect(surf, (245, 158, 11), plat_rect, width=2, border_radius=4)

        # 3. Guidance Cone / Latch Horns
        horn_poly = [
            (px - 14, py - 10),
            (px - 2, py),
            (px - 14, py + 10),
        ]
        pygame.draw.polygon(surf, (16, 185, 129), horn_poly)

        # 4. Flashing Dock Beacon Light
        beacon_color = (52, 211, 153) if (int(self.world.current_time * 2) % 2 == 0) else (6, 95, 70)
        pygame.draw.circle(surf, beacon_color, (px + 10, py), 5)
        pygame.draw.circle(surf, (255, 255, 255), (px + 10, py), 2)

        # Tag
        d_lbl = self.font_mono.render("GOAL NODE (Dock)", True, (56, 189, 248))
        surf.blit(d_lbl, (px - d_lbl.get_width() // 2, py - plat_size - 16))

    def _draw_waypoints(self, surf: pygame.Surface):
        """Draw mission inspection waypoint targets with dynamic completion color."""
        cur_wp_idx = self.planner.current_wp_idx
        for idx, (wx, wy) in enumerate(self.sim_cfg.waypoints):
            px, py = self.world_to_screen(wx, wy)
            is_active = (idx == cur_wp_idx)
            is_past = (idx < cur_wp_idx)

            color = (56, 189, 248) if is_active else ((100, 116, 139) if is_past else (203, 213, 225))
            size = 8 if is_active else 5

            # Diamond marker
            diamond = [
                (px, py - size),
                (px + size, py),
                (px, py + size),
                (px - size, py),
            ]
            pygame.draw.polygon(surf, color, diamond)
            pygame.draw.polygon(surf, (15, 23, 42), diamond, 1)

            lbl = self.font_mono.render(f"NODE {idx+1}", True, color)
            surf.blit(lbl, (px + 10, py - 6))

    def _draw_return_certificate_path(self, surf: pygame.Surface):
        """Draw active A* certified return corridor back to docking station."""
        if not self.step_out or not self.step_out.certificate_result.return_path:
            return

        cert = self.step_out.certificate_result
        path = cert.return_path
        if len(path) < 2:
            return

        screen_pts = [self.world_to_screen(pt[0], pt[1]) for pt in path]

        # Draw glowing path
        is_valid = cert.is_valid
        glow_color = (16, 185, 129, 60) if is_valid else (239, 68, 68, 60)
        line_color = (52, 211, 153) if is_valid else (248, 113, 113)

        # Halo / glow line
        glow_surf = pygame.Surface((self.view_w, self.view_h), pygame.SRCALPHA)
        pygame.draw.lines(glow_surf, glow_color, False, screen_pts, 8)
        surf.blit(glow_surf, (0, 0))

        # Sharp centerline
        pygame.draw.lines(surf, line_color, False, screen_pts, 2)

    def _draw_mpc_trajectory(self, surf: pygame.Surface):
        """Draw planned CasADi/IPOPT 10-step horizon trajectory."""
        if not self.step_out or not self.step_out.planned_trajectory:
            return

        sol = self.step_out.planned_trajectory
        if not sol.success or sol.planned_positions is None or len(sol.planned_positions) < 2:
            return

        pts = [self.world_to_screen(float(sol.planned_positions[i, 0]), float(sol.planned_positions[i, 1])) for i in range(len(sol.planned_positions))]
        pygame.draw.lines(surf, (168, 85, 247), False, pts, 2)
        for pt in pts:
            pygame.draw.circle(surf, (216, 180, 254), pt, 2)

    def _draw_dynamic_obstacles(self, surf: pygame.Surface):
        """Draw dynamic subsea obstacles, survey ROV chassis, headlights, and uncertainty tubes."""
        t = self.world.current_time

        # Draw prediction uncertainty tubes
        if self.step_out:
            for tube in self.step_out.all_obstacle_tubes:
                tube_surf = pygame.Surface((self.view_w, self.view_h), pygame.SRCALPHA)
                for pt_idx in range(len(tube.positions)):
                    pos = tube.positions[pt_idx]
                    tube_r = tube.tube_radii[pt_idx]
                    px, py = self.world_to_screen(float(pos[0]), float(pos[1]))
                    pix_r = max(3, int(tube_r * self.pixels_per_meter))

                    # 2-sigma uncertainty tube disk
                    pygame.draw.circle(tube_surf, (239, 68, 68, 16), (px, py), pix_r)
                    pygame.draw.circle(tube_surf, (239, 68, 68, 50), (px, py), pix_r, 1)
                surf.blit(tube_surf, (0, 0))

        # Draw actual obstacles
        for obs in self.world.obstacles.dynamic_obstacles:
            if t < obs.active_from:
                continue
            px, py = self.world_to_screen(obs.x, obs.y)
            rad = max(6, int(obs.radius * self.pixels_per_meter))

            # Heading of obstacle
            obs_psi = math.atan2(obs.vy, obs.vx) if (obs.vx != 0 or obs.vy != 0) else 0.0

            # 1. Forward Headlights Cone (illuminating seawater)
            headlight_surf = pygame.Surface((self.view_w, self.view_h), pygame.SRCALPHA)
            cone_dist = 50
            cone_spread = 0.5
            p1 = (px, py)
            p2 = (
                px + int(cone_dist * math.cos(obs_psi - cone_spread)),
                py - int(cone_dist * math.sin(obs_psi - cone_spread)),
            )
            p3 = (
                px + int(cone_dist * math.cos(obs_psi + cone_spread)),
                py - int(cone_dist * math.sin(obs_psi + cone_spread)),
            )
            pygame.draw.polygon(headlight_surf, (254, 240, 138, 45), [p1, p2, p3])
            surf.blit(headlight_surf, (0, 0))

            # 2. Obstacle Chassis
            obs_surf = pygame.Surface((rad * 2 + 4, rad * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(obs_surf, (220, 38, 38, 80), (rad + 2, rad + 2), rad)
            pygame.draw.circle(obs_surf, (239, 68, 68), (rad + 2, rad + 2), rad, 2)
            # Internal yellow buoyancy pack
            pygame.draw.rect(
                obs_surf,
                (250, 204, 21),
                (rad + 2 - rad // 2, rad + 2 - rad // 2, rad, rad),
                border_radius=2,
            )
            surf.blit(obs_surf, (px - rad - 2, py - rad - 2))

            # 3. Velocity vector arrow
            v_len = int(math.hypot(obs.vx, obs.vy) * self.pixels_per_meter * 2.0)
            if v_len > 2:
                arrow_end = (px + int(v_len * math.cos(obs_psi)), py - int(v_len * math.sin(obs_psi)))
                pygame.draw.line(surf, (254, 202, 202), (px, py), arrow_end, 2)

            # Label
            lbl = self.font_mono.render(f"{obs.id.upper()}", True, (252, 165, 165))
            surf.blit(lbl, (px - lbl.get_width() // 2, py - rad - 14))

    def _draw_resident_auv(self, surf: pygame.Surface):
        """Draw realistic AUV hull, thruster wake plumes, sonar sweep, and adaptive d_safe circle."""
        st = self.world.state
        px, py = self.world_to_screen(st.x, st.y)

        # 1. Adaptive Safety Distance Envelope (d_safe)
        if self.step_out:
            d_safe = self.step_out.current_d_safe
            pix_d_safe = int(d_safe * self.pixels_per_meter)

            # Pulsing color depending on mode
            mode = self.step_out.current_mode
            if mode == PlannerMode.AVOID:
                ring_color = (239, 68, 68, 90)
                line_color = (248, 113, 113)
            elif mode == PlannerMode.HOLD or mode == PlannerMode.RETURN:
                ring_color = (245, 158, 11, 70)
                line_color = (251, 191, 36)
            else:
                ring_color = (56, 189, 248, 40)
                line_color = (56, 189, 248)

            d_safe_surf = pygame.Surface((pix_d_safe * 2 + 4, pix_d_safe * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(d_safe_surf, ring_color, (pix_d_safe + 2, pix_d_safe + 2), pix_d_safe)
            pygame.draw.circle(d_safe_surf, line_color, (pix_d_safe + 2, pix_d_safe + 2), pix_d_safe, 1)
            surf.blit(d_safe_surf, (px - pix_d_safe - 2, py - pix_d_safe - 2))

            # d_safe radius tag
            d_lbl = self.font_mono.render(f"d_safe: {d_safe:.1f}m", True, line_color)
            surf.blit(d_lbl, (px + pix_d_safe + 4, py - 6))

        # 2. Forward Sonar Acoustic Scan Cone
        sonar_surf = pygame.Surface((self.view_w, self.view_h), pygame.SRCALPHA)
        sonar_range_pix = int(12.0 * self.pixels_per_meter)
        half_fov = 0.55  # ~32 degrees
        sweep_offset = math.sin(self.sonar_sweep_angle) * 0.15

        c_pt = (px, py)
        l_pt = (
            px + int(sonar_range_pix * math.cos(st.psi + half_fov + sweep_offset)),
            py - int(sonar_range_pix * math.sin(st.psi + half_fov + sweep_offset)),
        )
        r_pt = (
            px + int(sonar_range_pix * math.cos(st.psi - half_fov + sweep_offset)),
            py - int(sonar_range_pix * math.sin(st.psi - half_fov + sweep_offset)),
        )
        pygame.draw.polygon(sonar_surf, (14, 165, 233, 18), [c_pt, l_pt, r_pt])
        pygame.draw.line(sonar_surf, (14, 165, 233, 50), c_pt, l_pt, 1)
        pygame.draw.line(sonar_surf, (14, 165, 233, 50), c_pt, r_pt, 1)
        surf.blit(sonar_surf, (0, 0))

        # 3. Thruster Wake Bubbles (Plumes)
        for b in self.wake_bubbles:
            bx, by = self.world_to_screen(b["x"], b["y"])
            if 0 <= bx < self.view_w and 0 <= by < self.view_h:
                h = b["health"]
                alpha = int(b["life"] * 180)
                # Color based on actuator health: Cyan (healthy) -> Amber (degraded) -> Red (failed)
                if h > 0.8:
                    col = (0, 240, 255, alpha)
                elif h > 0.4:
                    col = (245, 158, 11, alpha)
                else:
                    col = (239, 68, 68, alpha)

                b_surf = pygame.Surface((int(b["size"] * 2), int(b["size"] * 2)), pygame.SRCALPHA)
                pygame.draw.circle(b_surf, col, (int(b["size"]), int(b["size"])), int(b["size"]))
                surf.blit(b_surf, (bx - int(b["size"]), by - int(b["size"])))

        # 4. Streamlined Resident AUV Hull
        hull_len_pix = int(1.2 * self.pixels_per_meter)
        hull_wid_pix = int(0.55 * self.pixels_per_meter)

        hull_surf = pygame.Surface((hull_len_pix * 2, hull_len_pix * 2), pygame.SRCALPHA)
        hc_x = hull_len_pix
        hc_y = hull_len_pix

        # Submarine Torpedo/Box Hull Contour
        nose_len = int(hull_len_pix * 0.45)
        tail_len = int(hull_len_pix * 0.40)
        half_w = hull_wid_pix // 2

        hull_pts = [
            (hc_x + nose_len + 4, hc_y),                     # Bow tip
            (hc_x + nose_len, hc_y - half_w),               # Bow top
            (hc_x - tail_len, hc_y - half_w),               # Mid top
            (hc_x - tail_len - 6, hc_y - half_w // 2),      # Stern top
            (hc_x - tail_len - 6, hc_y + half_w // 2),      # Stern bottom
            (hc_x - tail_len, hc_y + half_w),               # Mid bottom
            (hc_x + nose_len, hc_y + half_w),               # Bow bottom
        ]

        # Draw yellow high-visibility marine hull
        pygame.draw.polygon(hull_surf, (245, 158, 11), hull_pts)
        pygame.draw.polygon(hull_surf, (15, 23, 42), hull_pts, 2)

        # Black payload mid-section striping
        pygame.draw.rect(
            hull_surf,
            (30, 41, 59),
            (hc_x - tail_len // 2, hc_y - half_w, int(hull_len_pix * 0.35), hull_wid_pix),
        )

        # Thruster Pods (4 pods mounted at body offsets)
        t_offsets = [
            (-tail_len, -half_w - 3),  # T1
            (-tail_len,  half_w + 3),  # T2
            ( nose_len // 2, -half_w - 3),  # T3
            ( nose_len // 2,  half_w + 3),  # T4
        ]
        for t_idx, (tox, toy) in enumerate(t_offsets):
            h_val = float(self.world.thrusters.true_health[t_idx])
            pod_col = (16, 185, 129) if h_val > 0.8 else ((245, 158, 11) if h_val > 0.4 else (239, 68, 68))
            pygame.draw.rect(hull_surf, pod_col, (hc_x + tox - 3, hc_y + toy - 2, 7, 5))
            pygame.draw.rect(hull_surf, (15, 23, 42), (hc_x + tox - 3, hc_y + toy - 2, 7, 5), 1)

        # Rotate hull to vehicle heading angle psi
        rot_hull = pygame.transform.rotate(hull_surf, math.degrees(st.psi))
        surf.blit(rot_hull, (px - rot_hull.get_width() // 2, py - rot_hull.get_height() // 2))

        # Heading vector line
        v_surge_len = max(8, int(math.hypot(st.u, st.v) * self.pixels_per_meter * 2.0))
        h_end = (px + int(v_surge_len * math.cos(st.psi)), py - int(v_surge_len * math.sin(st.psi)))
        pygame.draw.line(surf, (254, 240, 138), (px, py), h_end, 2)

    def _draw_viewport_overlay(self, surf: pygame.Surface):
        """Draw viewport status tags, current vector indicator, and camera follow badge."""
        # Top-left scenario tag
        tag = self.font_header.render(f"SCENARIO: {self.raw_data.get('name', 'Scenario')}", True, (226, 232, 240))
        surf.blit(tag, (14, 12))

        method_tag = self.font_mono.render(f"PLANNER METHOD: {self.method.upper()}", True, (56, 189, 248))
        surf.blit(method_tag, (14, 32))

        # Current vector compass overlay (bottom-left)
        cur = self.world.currents.get_current(self.world.state.x, self.world.state.y)
        cur_spd = math.hypot(cur[0], cur[1])
        cur_ang = math.atan2(cur[1], cur[0])

        comp_x, comp_y = 50, self.view_h - 50
        pygame.draw.circle(surf, (15, 23, 42, 180), (comp_x, comp_y), 24)
        pygame.draw.circle(surf, (56, 189, 248), (comp_x, comp_y), 24, 1)

        # Needle
        needle_end = (
            comp_x + int(18 * math.cos(cur_ang)),
            comp_y - int(18 * math.sin(cur_ang)),
        )
        pygame.draw.line(surf, (56, 189, 248), (comp_x, comp_y), needle_end, 2)
        pygame.draw.circle(surf, (255, 255, 255), (comp_x, comp_y), 3)

        c_txt = self.font_mono.render(f"Vc: {cur_spd:.2f} m/s", True, (148, 163, 184))
        surf.blit(c_txt, (comp_x - c_txt.get_width() // 2, comp_y + 28))

    def _draw_hud(self, surf: pygame.Surface):
        """Draw complete right-side diagnostic HUD, health bars, and certified margin."""
        # HUD Panel Background
        surf.fill((11, 18, 29))
        pygame.draw.line(surf, (30, 41, 59), (0, 0), (0, self.height), 2)

        y = 14

        # Title
        t_txt = self.font_title.render("TELEMETRY & HEALTH", True, (241, 245, 249))
        surf.blit(t_txt, (18, y))
        y += 28

        # --- Mode Badge & Time ---
        mode_val = self.step_out.current_mode if self.step_out else PlannerMode.MISSION
        mode_colors = {
            PlannerMode.MISSION: (2, 132, 199),
            PlannerMode.AVOID: (220, 38, 38),
            PlannerMode.PROBE: (124, 58, 237),
            PlannerMode.HOLD: (217, 119, 6),
            PlannerMode.RETURN: (147, 51, 234),
        }
        b_col = mode_colors.get(mode_val, (71, 85, 105))

        # Mode Box
        mode_rect = pygame.Rect(18, y, 170, 26)
        pygame.draw.rect(surf, b_col, mode_rect, border_radius=4)
        m_txt = self.font_badge.render(f"MODE: {mode_val.value.upper()}", True, (255, 255, 255))
        surf.blit(m_txt, (mode_rect.centerx - m_txt.get_width() // 2, mode_rect.centery - m_txt.get_height() // 2))

        # Time & Speed Box
        spd_str = f"{self.sim_speed:.1f}x LIVE" if not self.paused else "PAUSED"
        time_rect = pygame.Rect(200, y, 160, 26)
        pygame.draw.rect(surf, (30, 41, 59), time_rect, border_radius=4)
        tm_txt = self.font_mono.render(f"T: {self.world.current_time:5.1f}s | {spd_str}", True, (226, 232, 240))
        surf.blit(tm_txt, (time_rect.centerx - tm_txt.get_width() // 2, time_rect.centery - tm_txt.get_height() // 2))

        y += 40

        # --- Section: Actuator Health Estimation vs Truth ---
        sec1 = self.font_header.render("ACTUATOR HEALTH MATRIX (Pf)", True, (148, 163, 184))
        surf.blit(sec1, (18, y))
        y += 20

        # 4 Thruster Health Bars
        belief = self.step_out.health_belief if self.step_out else None
        bar_w = 260
        bar_h = 14

        for i in range(4):
            th_true = float(self.world.thrusters.true_health[i])
            th_est = float(belief.mean[i]) if belief is not None else 1.0
            p05 = float(belief.percentile_05[i]) if belief is not None else 0.95
            p95 = float(belief.percentile_95[i]) if belief is not None else 1.0

            # Label
            lbl = self.font_mono.render(f"T{i+1}:", True, (226, 232, 240))
            surf.blit(lbl, (18, y))

            # Progress Bar Background
            bx = 55
            pygame.draw.rect(surf, (20, 30, 42), (bx, y + 1, bar_w, bar_h), border_radius=3)

            # Fill bar based on posterior mean
            fill_w = max(0, min(bar_w, int(bar_w * th_est)))
            fill_col = (16, 185, 129) if th_est > 0.75 else ((245, 158, 11) if th_est > 0.40 else (239, 68, 68))
            pygame.draw.rect(surf, fill_col, (bx, y + 1, fill_w, bar_h), border_radius=3)

            # Uncertainty Whiskers (p05 to p95)
            w_left = bx + int(bar_w * max(0.0, p05))
            w_right = bx + int(bar_w * min(1.0, p95))
            pygame.draw.line(surf, (255, 255, 255), (w_left, y + bar_h // 2), (w_right, y + bar_h // 2), 2)
            pygame.draw.line(surf, (255, 255, 255), (w_left, y + 2), (w_left, y + bar_h - 1), 1)
            pygame.draw.line(surf, (255, 255, 255), (w_right, y + 2), (w_right, y + bar_h - 1), 1)

            # Ground truth marker (vertical tick mark)
            true_px = bx + int(bar_w * th_true)
            pygame.draw.line(surf, (250, 204, 21), (true_px, y - 2), (true_px, y + bar_h + 3), 2)

            # Percentage text
            p_txt = self.font_mono.render(f"{th_est*100:3.0f}%", True, (203, 213, 225))
            surf.blit(p_txt, (bx + bar_w + 8, y + 1))

            y += 22

        # Legend for health bar
        leg_lbl = self.font_mono.render("[Gold Tick: Ground Truth | White: 90% CI]", True, (100, 116, 139))
        surf.blit(leg_lbl, (55, y))
        y += 24

        # --- Section: Battery & Certified Return Margin ---
        sec2 = self.font_header.render("ENERGY & RETURN CERTIFICATE", True, (148, 163, 184))
        surf.blit(sec2, (18, y))
        y += 20

        # Battery Bar
        soc = self.world.battery.state_of_charge
        e_rem_wh = self.world.battery.remaining_energy / 3600.0
        e_cap_wh = self.world.battery.capacity_joules / 3600.0
        e_res_wh = self.world.battery.reserve_energy / 3600.0

        b_lbl = self.font_mono.render(f"Battery: {soc*100:4.1f}% ({e_rem_wh:.1f} / {e_cap_wh:.1f} Wh)", True, (226, 232, 240))
        surf.blit(b_lbl, (18, y))
        y += 18

        pygame.draw.rect(surf, (20, 30, 42), (18, y, 340, 10), border_radius=3)
        b_fill = max(0, min(340, int(340 * soc)))
        b_col = (16, 185, 129) if soc > 0.40 else ((245, 158, 11) if soc > 0.20 else (239, 68, 68))
        pygame.draw.rect(surf, b_col, (18, y, b_fill, 10), border_radius=3)

        # Reserve line
        res_px = 18 + int(340 * (e_res_wh / e_cap_wh))
        pygame.draw.line(surf, (239, 68, 68), (res_px, y - 2), (res_px, y + 12), 2)
        y += 18

        # Certified Return Energy Margin (Hero Readout)
        cert = self.step_out.certificate_result if self.step_out else None
        margin_wh = cert.energy_margin_wh if cert else 0.0
        is_cert_valid = cert.is_valid if cert else True

        margin_box = pygame.Rect(18, y, 340, 44)
        m_bg = (6, 78, 59) if is_cert_valid else (127, 29, 29)
        m_border = (16, 185, 129) if is_cert_valid else (239, 68, 68)
        pygame.draw.rect(surf, m_bg, margin_box, border_radius=6)
        pygame.draw.rect(surf, m_border, margin_box, width=1, border_radius=6)

        m_status = "CERTIFIED SAFE RETURN" if is_cert_valid else "RETURN AT RISK / ABORT"
        status_txt = self.font_bold.render(m_status, True, (255, 255, 255))
        surf.blit(status_txt, (margin_box.centerx - status_txt.get_width() // 2, y + 4))

        val_txt = self.font_title.render(f"Margin: +{margin_wh:.1f} Wh" if margin_wh >= 0 else f"Margin: {margin_wh:.1f} Wh", True, (255, 255, 255))
        surf.blit(val_txt, (margin_box.centerx - val_txt.get_width() // 2, y + 20))
        y += 54

        # --- Section: Kinematics & Collision Clearance ---
        sec3 = self.font_header.render("VEHICLE STATE & CLEARANCE", True, (148, 163, 184))
        surf.blit(sec3, (18, y))
        y += 20

        st = self.world.state
        k_txt = self.font_mono.render(f"Pos: ({st.x:5.1f}, {st.y:5.1f})m | Psi: {math.degrees(st.psi):5.1f}°", True, (226, 232, 240))
        surf.blit(k_txt, (18, y))
        y += 18

        vel_txt = self.font_mono.render(f"Vel: u={st.u:4.2f} v={st.v:4.2f} m/s | r={math.degrees(st.r):4.1f}°/s", True, (203, 213, 225))
        surf.blit(vel_txt, (18, y))
        y += 18

        # Clearance to closest obstacle
        _, _, clearance = self.world.obstacles.check_collision(
            st.x, st.y, self.world.dynamics.radius, current_time=self.world.current_time
        )
        d_safe_val = self.step_out.current_d_safe if self.step_out else 2.3
        clr_col = (16, 185, 129) if clearance > d_safe_val else ((245, 158, 11) if clearance > 0.5 else (239, 68, 68))

        clr_txt = self.font_mono.render(f"Obstacle Clear: {clearance:4.2f}m (d_safe: {d_safe_val:4.2f}m)", True, clr_col)
        surf.blit(clr_txt, (18, y))
        y += 18

        min_clr_txt = self.font_mono.render(f"Min Clear Recorded: {self.min_clearance_recorded:4.2f}m", True, (148, 163, 184))
        surf.blit(min_clr_txt, (18, y))
        y += 28

        # --- Section: Interactive Controls Legend ---
        sec4 = self.font_header.render("KEYBOARD CONTROLS", True, (148, 163, 184))
        surf.blit(sec4, (18, y))
        y += 20

        keys = [
            ("[SPACE]", "Pause / Play Simulation"),
            ("[1] [2] [5]", "Sim Speed (1x, 2x, 5x)"),
            ("[M]", "Toggle Proposed vs Conventional"),
            ("[F]", "Trigger Fault: 50% loss on T3"),
            ("[C]", "Toggle Camera Tracking"),
            ("[R]", "Restart Scenario from Start"),
            ("[ESC]", "Exit Visualizer"),
        ]
        for key_name, key_desc in keys:
            k_n = self.font_bold.render(f"{key_name:<11}", True, (56, 189, 248))
            k_d = self.font_mono.render(key_desc, True, (203, 213, 225))
            surf.blit(k_n, (18, y))
            surf.blit(k_d, (100, y))
            y += 17

    def _draw_completion_overlay(self):
        """Draw final mission outcome banner across the screen."""
        banner_w = 640
        banner_h = 160
        bx = (self.width - banner_w) // 2
        by = (self.height - banner_h) // 2

        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (0, 0))

        # Status box
        is_succ = ("DOCKED" in self.completion_reason) and (not self.collision_detected)
        box_col = (6, 78, 59) if is_succ else (127, 29, 29)
        border_col = (16, 185, 129) if is_succ else (239, 68, 68)

        card = pygame.Rect(bx, by, banner_w, banner_h)
        pygame.draw.rect(self.screen, box_col, card, border_radius=8)
        pygame.draw.rect(self.screen, border_col, card, width=2, border_radius=8)

        head_txt = "MISSION ACCOMPLISHED" if is_succ else "MISSION TERMINATED"
        h_ren = self.font_title.render(head_txt, True, (255, 255, 255))
        self.screen.blit(h_ren, (card.centerx - h_ren.get_width() // 2, by + 18))

        r_ren = self.font_header.render(self.completion_reason, True, (226, 232, 240))
        self.screen.blit(r_ren, (card.centerx - r_ren.get_width() // 2, by + 48))

        margin = self.step_out.certificate_result.energy_margin_wh if self.step_out else 0.0
        stats_txt = f"Min Clearance: {self.min_clearance_recorded:.2f}m | Dock Margin: {margin:.1f}Wh | Near-Misses: {self.near_misses_count}"
        s_ren = self.font_mono.render(stats_txt, True, (203, 213, 225))
        self.screen.blit(s_ren, (card.centerx - s_ren.get_width() // 2, by + 85))

        rst_txt = self.font_bold.render("Press [R] to Restart | Press [ESC] to Exit", True, (250, 204, 21))
        self.screen.blit(rst_txt, (card.centerx - rst_txt.get_width() // 2, by + 120))

    def run_live(self, target_fps: int = 30):
        """Execute interactive live real-time simulation loop."""
        running = True
        dt_accum = 0.0
        last_time = time.time()

        while running:
            now = time.time()
            elapsed = now - last_time
            last_time = now

            # Process input events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_1:
                        self.sim_speed = 1.0
                    elif event.key == pygame.K_2:
                        self.sim_speed = 2.0
                    elif event.key == pygame.K_5:
                        self.sim_speed = 5.0
                    elif event.key == pygame.K_c:
                        self.camera_follow = not self.camera_follow
                    elif event.key == pygame.K_r:
                        self._init_simulation()
                    elif event.key == pygame.K_f:
                        # Manual fault injection: immediately drop thruster 3 by 50%
                        self.world.thrusters.inject_fault(
                            fault_type="abrupt",
                            time_sec=self.world.current_time,
                            severity=0.50,
                            target_thruster=2,
                        )
                    elif event.key == pygame.K_m:
                        # Toggle method between proposed and conventional
                        self.method = "conventional" if self.method == "proposed" else "proposed"
                        self._init_simulation()

            # Advance simulation in fixed dt steps
            if not self.paused and not self.mission_complete:
                dt_accum += elapsed * self.sim_speed
                step_dt = self.sim_cfg.dt
                # Step up to max 5 steps per frame to prevent death spirals
                steps_done = 0
                while dt_accum >= step_dt and steps_done < 5:
                    self.step_simulation()
                    dt_accum -= step_dt
                    steps_done += 1

            # Render graphics
            self.render()
            self.clock.tick(target_fps)

        pygame.quit()

    def record_to_video(self, output_path: str, fps: int = 30, speed_multiplier: float = 1.0):
        """Step headless and record entire simulation directly to MP4 video file."""
        print(f"=== Recording Live Simulation to {output_path} ===", flush=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, float(fps), (self.width, self.height))

        step_dt = self.sim_cfg.dt
        frame_interval_sim = 1.0 / (fps / speed_multiplier)
        sim_time_accum = 0.0
        frame_count = 0

        while not self.mission_complete and self.world.current_time < self.sim_cfg.total_time:
            self.step_simulation()
            sim_time_accum += step_dt

            # Write frame when simulated interval elapses
            if sim_time_accum >= frame_interval_sim:
                sim_time_accum -= frame_interval_sim
                self.render()

                # Convert Pygame surface to OpenCV BGR image
                rgb_str = pygame.image.tostring(self.screen, "RGB")
                frame_np = np.frombuffer(rgb_str, dtype=np.uint8).reshape((self.height, self.width, 3))
                bgr_frame = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)
                frame_count += 1

                if frame_count % (fps * 2) == 0:
                    print(f"Recorded {frame_count} frames (T={self.world.current_time:.1f}s)...", flush=True)

        # Hold last frame for 2 seconds
        self.render()
        rgb_str = pygame.image.tostring(self.screen, "RGB")
        frame_np = np.frombuffer(rgb_str, dtype=np.uint8).reshape((self.height, self.width, 3))
        bgr_frame = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        for _ in range(fps * 2):
            writer.write(bgr_frame)

        writer.release()
        pygame.quit()
        print(f"=== Video Successfully Saved! ({frame_count} frames, {os.path.getsize(output_path) / 1e6:.2f} MB) ===", flush=True)
