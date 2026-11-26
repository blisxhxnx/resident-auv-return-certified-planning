"""Underwater 3D PyBullet world representation.

Constructs the seabed, subsea pipeline, static and dynamic obstacles,
ocean current vectors, and mission beacons.
"""

import math
from typing import Dict, List, Optional, Tuple
import pybullet as p
import pybullet_data

from ..config import WorldConfig, PlanningConfig
from .obstacles import Obstacle, ObstacleManager
from .ocean_currents import OceanCurrentField


class UnderwaterWorld:
    """Manages the 3D physics environment and physical assets in PyBullet."""

    def __init__(self,
                 world_config: WorldConfig = None,
                 obstacle_manager: ObstacleManager = None,
                 current_field: OceanCurrentField = None,
                 use_gui: bool = True):
        self.config = world_config or WorldConfig()
        self.obstacle_mgr = obstacle_manager or ObstacleManager()
        self.current_field = current_field or OceanCurrentField()
        self.use_gui = use_gui

        self.physics_client: int = -1
        self.seabed_id: int = -1
        self.pipeline_ids: List[int] = []
        self.obstacle_body_map: Dict[int, int] = {}  # obstacle_id -> pybullet_body_id
        self.beacon_ids: List[int] = []
        self.debug_line_ids: List[int] = []
        self.current_arrow_ids: List[int] = []

        self._init_pybullet()
        self._build_environment()

    def _init_pybullet(self):
        """Connect to PyBullet with fallback to DIRECT mode if GUI is unavailable."""
        if self.use_gui:
            try:
                self.physics_client = p.connect(p.GUI)
                if self.physics_client < 0:
                    print("[World] GUI connection failed. Falling back to DIRECT mode.")
                    self.physics_client = p.connect(p.DIRECT)
                    self.use_gui = False
            except Exception as e:
                print(f"[World] PyBullet GUI exception: {e}. Falling back to DIRECT mode.")
                self.physics_client = p.connect(p.DIRECT)
                self.use_gui = False
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -2.0)  # Gentle underwater gravity

        if self.use_gui:
            # Configure visualizer for clean scientific display
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
            # Position camera with elevated diagonal view of pipeline
            p.resetDebugVisualizerCamera(
                cameraDistance=28.0,
                cameraYaw=-50.0,
                cameraPitch=-38.0,
                cameraTargetPosition=[20.0, 12.0, 1.0]
            )

    def _build_environment(self):
        """Build seabed, pipeline, beacons, and obstacles in PyBullet."""
        self._create_seabed()
        self._create_pipeline()
        self._create_beacons()
        self._create_obstacles()
        self.render_ocean_currents()

    def _create_seabed(self):
        """Construct the underwater seabed terrain."""
        center_x = (self.config.x_min + self.config.x_max) * 0.5
        center_y = (self.config.y_min + self.config.y_max) * 0.5
        half_x = (self.config.x_max - self.config.x_min) * 0.5 + 4.0
        half_y = (self.config.y_max - self.config.y_min) * 0.5 + 4.0
        half_z = 0.2

        # Dark marine silt/sand floor
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_x, half_y, half_z])
        vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_x, half_y, half_z],
                                     rgbaColor=[0.16, 0.28, 0.35, 1.0])
        self.seabed_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=[center_x, center_y, -half_z]
        )

        # Add gentle undulations / seabed rocks
        bathymetry_mounds = [
            (5.0, 20.0, 0.4, 3.5),
            (25.0, 3.0, 0.5, 4.0),
            (35.0, 22.0, 0.4, 3.0),
            (18.0, 21.0, 0.3, 3.0)
        ]
        for bx, by, bz, br in bathymetry_mounds:
            m_col = p.createCollisionShape(p.GEOM_SPHERE, radius=br)
            m_vis = p.createVisualShape(p.GEOM_SPHERE, radius=br,
                                       rgbaColor=[0.18, 0.30, 0.38, 1.0])
            p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=m_col,
                baseVisualShapeIndex=m_vis,
                basePosition=[bx, by, -br + bz]
            )

    def _create_pipeline(self):
        """Construct subsea pipeline segments and concrete support saddles."""
        pts = self.config.pipeline_waypoints
        pipe_r = self.config.pipeline_radius
        pipe_z = self.config.pipeline_depth

        for i in range(len(pts) - 1):
            p1 = pts[i]
            p2 = pts[i + 1]
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = math.hypot(dx, dy)
            mid_x = (p1[0] + p2[0]) * 0.5
            mid_y = (p1[1] + p2[1]) * 0.5

            # In PyBullet, cylinder primary axis is Z. Compute quaternion to rotate Z onto (dx, dy, 0)
            yaw = math.atan2(dy, dx)
            pitch = 0.0
            # Rotate +Z into +X then rotate by yaw
            # Quaternion rotating Z (0,0,1) into direction (cos(yaw), sin(yaw), 0)
            orn = p.getQuaternionFromEuler([0, math.pi / 2.0, yaw])

            col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=pipe_r, height=length)
            # High-visibility subsea pipeline orange with protective coating
            vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=pipe_r, length=length,
                                         rgbaColor=[0.82, 0.45, 0.12, 1.0])
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=[mid_x, mid_y, pipe_z],
                baseOrientation=orn
            )
            self.pipeline_ids.append(body_id)

            # Concrete support sleeper/saddle at segment joint
            saddle_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.8, pipe_z * 0.5])
            saddle_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.5, 0.8, pipe_z * 0.5],
                                             rgbaColor=[0.4, 0.42, 0.45, 1.0])
            p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=saddle_col,
                baseVisualShapeIndex=saddle_vis,
                basePosition=[p1[0], p1[1], pipe_z * 0.5]
            )

    def _create_beacons(self):
        """Place start (green) and goal (red) mission markers."""
        sx, sy = self.config.start_pos
        gx, gy = self.config.goal_pos

        # Start beacon: Bright green docking platform
        s_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.9, length=0.4,
                                    rgbaColor=[0.1, 0.9, 0.2, 0.9])
        s_body = p.createMultiBody(baseMass=0.0, baseVisualShapeIndex=s_vis,
                                  basePosition=[sx, sy, 0.2])
        self.beacon_ids.append(s_body)

        # Goal beacon: Bright red destination beacon
        g_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.9, length=0.4,
                                    rgbaColor=[0.95, 0.15, 0.15, 0.9])
        g_body = p.createMultiBody(baseMass=0.0, baseVisualShapeIndex=g_vis,
                                  basePosition=[gx, gy, 0.2])
        self.beacon_ids.append(g_body)

    def _create_obstacles(self):
        """Spawn PyBullet physics & visual bodies for all obstacles in manager."""
        for obs in self.obstacle_mgr.obstacles:
            self._spawn_single_obstacle(obs)

    def _spawn_single_obstacle(self, obs: Obstacle):
        """Create PyBullet body for one obstacle."""
        half_h = obs.height * 0.5
        r = obs.radius
        z_pos = half_h

        if obs.shape_type == "box":
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=[r * 0.8, r * 0.8, half_h])
            vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=[r * 0.8, r * 0.8, half_h],
                                         rgbaColor=list(obs.color))
        elif obs.shape_type == "boulder":
            col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=r)
            vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=r,
                                         rgbaColor=list(obs.color))
            z_pos = r
        else:  # "rock" or cylinder
            col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=obs.height)
            vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=obs.height,
                                         rgbaColor=list(obs.color))

        body_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=[obs.x, obs.y, z_pos]
        )
        obs.pybullet_id = body_id
        self.obstacle_body_map[obs.id] = body_id

    def add_dynamic_obstacle(self, x: float, y: float, radius: float = 1.3, height: float = 1.6) -> Obstacle:
        """Dynamically spawn an obstacle during runtime."""
        obs = self.obstacle_mgr.add_obstacle(x, y, radius=radius, height=height, is_dynamic=True)
        self._spawn_single_obstacle(obs)
        return obs

    def remove_obstacle_by_id(self, obstacle_id: int) -> bool:
        """Remove an obstacle from simulation."""
        obs = self.obstacle_mgr.remove_obstacle(obstacle_id)
        if obs and obs.id in self.obstacle_body_map:
            body_id = self.obstacle_body_map.pop(obs.id)
            p.removeBody(body_id)
            return True
        return False

    def render_ocean_currents(self):
        """Draw 3D vector arrows representing the ocean current field."""
        if not self.use_gui:
            return

        for line_id in self.current_arrow_ids:
            p.removeUserDebugItem(line_id)
        self.current_arrow_ids.clear()

        # Sample grid points
        pts, vectors = self.current_field.sample_grid_vectors(
            (self.config.x_min, self.config.x_max),
            (self.config.y_min, self.config.y_max),
            step=5.0
        )

        arrow_z = 2.4
        arrow_scale = 1.6
        arrow_color = [0.2, 0.7, 0.9]  # Cyan

        for (x, y), (u, v) in zip(pts, vectors):
            mag = math.hypot(u, v)
            if mag < 0.05:
                continue

            dx = u * arrow_scale
            dy = v * arrow_scale
            start_pos = [x, y, arrow_z]
            end_pos = [x + dx, y + dy, arrow_z]

            # Main arrow shaft
            lid = p.addUserDebugLine(start_pos, end_pos, lineColorRGB=arrow_color, lineWidth=2.0)
            self.current_arrow_ids.append(lid)

            # Arrow tip wings
            wing_len = 0.4
            angle = math.atan2(dy, dx)
            w1_x = end_pos[0] - wing_len * math.cos(angle - 0.5)
            w1_y = end_pos[1] - wing_len * math.sin(angle - 0.5)
            w2_x = end_pos[0] - wing_len * math.cos(angle + 0.5)
            w2_y = end_pos[1] - wing_len * math.sin(angle + 0.5)

            lid1 = p.addUserDebugLine(end_pos, [w1_x, w1_y, arrow_z], lineColorRGB=arrow_color, lineWidth=2.0)
            lid2 = p.addUserDebugLine(end_pos, [w2_x, w2_y, arrow_z], lineColorRGB=arrow_color, lineWidth=2.0)
            self.current_arrow_ids.extend([lid1, lid2])

    def step(self):
        """Advance PyBullet physics."""
        p.stepSimulation()

    def disconnect(self):
        """Safely disconnect PyBullet."""
        if self.physics_client >= 0:
            p.disconnect(self.physics_client)
            self.physics_client = -1
