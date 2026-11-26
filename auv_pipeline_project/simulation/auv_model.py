"""AUV 3D model construction and kinematics in PyBullet.

Represents a yellow cylindrical Autonomous Underwater Vehicle equipped
with bow nosecone, stern propeller thruster shroud, and stabilizing fins.
"""

import math
from typing import List, Tuple
import pybullet as p

from ..config import AUVConfig


class AUVModel:
    """Yellow torpedo-class Autonomous Underwater Vehicle model."""

    def __init__(self, config: AUVConfig = None, init_pos: Tuple[float, float, float] = (2.0, 5.0, 1.8)):
        self.config = config or AUVConfig()
        self.body_id: int = -1
        self.length = self.config.body_length
        self.radius = self.config.body_radius
        self.init_pos = init_pos
        self.current_pos = list(init_pos)
        self.current_yaw = 0.0

        self._spawn()

    def _spawn(self):
        """Construct the multi-link AUV body in PyBullet."""
        half_len = self.length * 0.5
        r = self.radius

        # Main cylindrical torso
        # Cylinder axis in PyBullet is Z; we rotate it 90 deg about Y so axis aligns with vehicle surge axis (X)
        torso_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=self.length)
        torso_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=self.length,
                                        rgbaColor=list(self.config.color_hull))

        # Links for nose cone, thruster, and 4 cruciform fins
        link_masses = [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05]
        link_col_indices = []
        link_vis_indices = []
        link_positions = []
        link_orientations = []
        link_inertial_pos = [[0, 0, 0]] * 7
        link_inertial_orn = [[0, 0, 0, 1]] * 7
        link_parent_indices = [0] * 7
        link_joint_types = [p.JOINT_FIXED] * 7
        link_joint_axes = [[0, 0, 1]] * 7

        # 1. Hemispherical Nosecone at bow (+X)
        nose_vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=list(self.config.color_hull))
        nose_col = p.createCollisionShape(p.GEOM_SPHERE, radius=r)
        link_col_indices.append(nose_col)
        link_vis_indices.append(nose_vis)
        link_positions.append([half_len, 0.0, 0.0])
        link_orientations.append([0, 0, 0, 1])

        # 2. Stern Thruster Propeller Shroud (-X)
        thruster_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r * 0.7, length=0.25,
                                           rgbaColor=[0.12, 0.12, 0.15, 1.0])
        thruster_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r * 0.7, height=0.25)
        link_col_indices.append(thruster_col)
        link_vis_indices.append(thruster_vis)
        link_positions.append([-half_len - 0.12, 0.0, 0.0])
        link_orientations.append(p.getQuaternionFromEuler([0, math.pi / 2.0, 0]))

        # 3-6. 4 Cruciform Stabilizer Fins (Dorsal +Z, Ventral -Z, Port +Y, Starboard -Y)
        fin_half_extents = [0.12, 0.02, 0.16]
        fin_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=fin_half_extents,
                                      rgbaColor=list(self.config.color_fins))
        fin_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=fin_half_extents)

        # Dorsal fin (+Z)
        link_col_indices.append(fin_col)
        link_vis_indices.append(fin_vis)
        link_positions.append([-half_len * 0.75, 0.0, r + 0.12])
        link_orientations.append([0, 0, 0, 1])

        # Ventral fin (-Z)
        link_col_indices.append(fin_col)
        link_vis_indices.append(fin_vis)
        link_positions.append([-half_len * 0.75, 0.0, -r - 0.12])
        link_orientations.append([0, 0, 0, 1])

        # Port fin (+Y)
        h_fin_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.12, 0.16, 0.02],
                                        rgbaColor=list(self.config.color_fins))
        h_fin_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.12, 0.16, 0.02])
        link_col_indices.append(h_fin_col)
        link_vis_indices.append(h_fin_vis)
        link_positions.append([-half_len * 0.75, r + 0.12, 0.0])
        link_orientations.append([0, 0, 0, 1])

        # Starboard fin (-Y)
        link_col_indices.append(h_fin_col)
        link_vis_indices.append(h_fin_vis)
        link_positions.append([-half_len * 0.75, -r - 0.12, 0.0])
        link_orientations.append([0, 0, 0, 1])

        # 7. Bow Inspection Spotlight / Acoustic Sensor
        light_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.08,
                                        rgbaColor=[0.9, 0.95, 1.0, 1.0])
        link_col_indices.append(-1)
        link_vis_indices.append(light_vis)
        link_positions.append([half_len + r * 0.8, 0.0, 0.0])
        link_orientations.append([0, 0, 0, 1])

        # Orientation: Rotate cylinder from Z to X
        base_orn = p.getQuaternionFromEuler([0, math.pi / 2.0, 0])

        self.body_id = p.createMultiBody(
            baseMass=25.0,
            baseCollisionShapeIndex=torso_col,
            baseVisualShapeIndex=torso_vis,
            basePosition=list(self.init_pos),
            baseOrientation=base_orn,
            linkMasses=link_masses,
            linkCollisionShapeIndices=link_col_indices,
            linkVisualShapeIndices=link_vis_indices,
            linkPositions=link_positions,
            linkOrientations=link_orientations,
            linkInertialFramePositions=link_inertial_pos,
            linkInertialFrameOrientations=link_inertial_orn,
            linkParentIndices=link_parent_indices,
            linkJointTypes=link_joint_types,
            linkJointAxis=link_joint_axes
        )

    def set_pose(self, pos: Tuple[float, float, float], yaw: float, pitch: float = 0.0):
        """Set position and attitude of AUV."""
        self.current_pos = list(pos)
        self.current_yaw = yaw
        # In base frame, X was aligned with cylinder height by rotating Y by 90 deg
        # Base Euler: Roll = pitch, Pitch = 90 deg, Yaw = yaw
        # Composed quaternion: Yaw -> Pitch -> Base cylinder tilt
        q_yaw = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        q_base = p.getQuaternionFromEuler([0.0, math.pi / 2.0 + pitch, 0.0])
        # Multiply quaternions: q_yaw * q_base
        final_orn = p.multiplyTransforms([0, 0, 0], q_yaw, [0, 0, 0], q_base)[1]

        p.resetBasePositionAndOrientation(self.body_id, list(pos), final_orn)

    def get_position(self) -> Tuple[float, float, float]:
        """Return current 3D position (x, y, z)."""
        pos, _ = p.getBasePositionAndOrientation(self.body_id)
        return (pos[0], pos[1], pos[2])

    def get_yaw(self) -> float:
        """Return current heading yaw angle in radians."""
        return self.current_yaw
