"""PyBullet 3D visual renderer helpers for paths, safety zones, and HUD."""

import math
from typing import Callable, Dict, List, Optional, Tuple
import pybullet as p

from ..planning.graph import NavigationGraph, Node


class WorldRenderer:
    """Manages debug lines, waypoints, safety boundaries, and 3D HUD in PyBullet."""

    def __init__(self, grid_to_world: Callable[[Node], Tuple[float, float]], use_gui: bool = True):
        self.grid_to_world = grid_to_world
        self.use_gui = use_gui

        self.path_line_ids: Dict[str, List[int]] = {}
        self.waypoint_marker_ids: List[int] = []
        self.clearance_line_ids: List[int] = []
        self.hud_text_id: Optional[int] = None

    def draw_path(self, path: List[Node], color_rgb: Tuple[float, float, float],
                  line_width: float = 3.0, tag: str = "lpa_star", z_offset: float = 1.8):
        """Draw 3D lines along path nodes in PyBullet."""
        if not self.use_gui:
            return

        # Clear existing lines for this tag
        self.clear_path(tag)
        self.path_line_ids[tag] = []

        if not path or len(path) < 2:
            return

        for i in range(len(path) - 1):
            p1 = self.grid_to_world(path[i])
            p2 = self.grid_to_world(path[i + 1])
            start_pos = [p1[0], p1[1], z_offset]
            end_pos = [p2[0], p2[1], z_offset]

            lid = p.addUserDebugLine(start_pos, end_pos, lineColorRGB=list(color_rgb), lineWidth=line_width)
            self.path_line_ids[tag].append(lid)

    def clear_path(self, tag: str):
        """Remove debug lines for specific tag."""
        if tag in self.path_line_ids:
            for lid in self.path_line_ids[tag]:
                p.removeUserDebugItem(lid)
            self.path_line_ids[tag].clear()

    def draw_obstacle_clearance(self, obstacles: list, clearance: float):
        """Draw safety clearance circles around obstacles on seabed."""
        if not self.use_gui:
            return

        for lid in self.clearance_line_ids:
            p.removeUserDebugItem(lid)
        self.clearance_line_ids.clear()

        num_segments = 16
        for obs in obstacles:
            eff_radius = obs.radius + clearance
            pts = []
            for k in range(num_segments + 1):
                ang = 2.0 * math.pi * k / num_segments
                x = obs.x + eff_radius * math.cos(ang)
                y = obs.y + eff_radius * math.sin(ang)
                pts.append([x, y, 0.08])

            color = [0.9, 0.3, 0.2] if obs.is_dynamic else [0.5, 0.5, 0.55]
            for i in range(len(pts) - 1):
                lid = p.addUserDebugLine(pts[i], pts[i + 1], lineColorRGB=color, lineWidth=1.5)
                self.clearance_line_ids.append(lid)

    def update_hud_text(self, text: str, pos: Tuple[float, float, float] = (1.0, 22.0, 6.0)):
        """Render floating 3D HUD text in PyBullet."""
        if not self.use_gui:
            return

        if self.hud_text_id is not None:
            p.removeUserDebugItem(self.hud_text_id)

        self.hud_text_id = p.addUserDebugText(
            text=text,
            textPosition=list(pos),
            textColorRGB=[1.0, 1.0, 1.0],
            textSize=1.3,
            lifeTime=0
        )

    def clear_all(self):
        """Clear all visual debug items."""
        if not self.use_gui:
            return
        for tag in list(self.path_line_ids.keys()):
            self.clear_path(tag)
        for lid in self.clearance_line_ids:
            p.removeUserDebugItem(lid)
        self.clearance_line_ids.clear()
        if self.hud_text_id is not None:
            p.removeUserDebugItem(self.hud_text_id)
            self.hud_text_id = None
