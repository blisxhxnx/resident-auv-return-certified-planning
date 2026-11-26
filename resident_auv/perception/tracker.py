"""Constant-velocity Kalman filter for subsea dynamic obstacle tracking."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from resident_auv.sim.sensors import ObstacleDetection


@dataclass
class TrackedObstacle:
    """Kalman filter track state for a single dynamic obstacle."""
    id: str
    radius: float                       # Physical obstacle radius (m)
    state: np.ndarray                   # [px, py, vx, vy]^T
    covariance: np.ndarray              # 4x4 estimation error covariance matrix P
    last_update_time: float
    confirmed: bool = False
    hit_count: int = 1
    miss_count: int = 0

    @property
    def position(self) -> np.ndarray:
        return self.state[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:].copy()

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.state[2:]))

    @property
    def position_uncertainty_radius(self) -> float:
        """2-sigma position uncertainty radius."""
        eigvals = np.linalg.eigvalsh(self.covariance[:2, :2])
        max_eig = max(float(np.max(eigvals)), 1e-4)
        return float(2.0 * np.sqrt(max_eig))


class ObstacleKalmanTracker:
    """Multi-target constant-velocity Kalman filter tracker for sonar detections."""

    def __init__(
        self,
        process_accel_std: float = 0.15, # Process noise standard deviation (m/s^2)
        max_miss_count: int = 10,        # Delete track after N missed cycles
    ):
        self.process_accel_std = process_accel_std
        self.max_miss_count = max_miss_count
        self.tracks: dict[str, TrackedObstacle] = {}
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=float)

    def get_tracks(self) -> list[TrackedObstacle]:
        """Return list of all currently tracked obstacles."""
        return list(self.tracks.values())

    def update(
        self,
        detections: list[ObstacleDetection],
        current_time: float,
        dt: float,
    ) -> list[TrackedObstacle]:
        """Predict existing tracks, match detections, and perform Kalman measurement updates."""
        # 1. State transition matrix F and process noise Q
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        
        q_var = self.process_accel_std**2
        dt2 = dt**2
        dt3 = dt**3 / 2.0
        dt4 = dt**4 / 4.0
        Q = q_var * np.array([
            [dt4, 0.0, dt3, 0.0],
            [0.0, dt4, 0.0, dt3],
            [dt3, 0.0, dt2, 0.0],
            [0.0, dt3, 0.0, dt2],
        ], dtype=float)

        # 2. Predict step for all active tracks
        for track in self.tracks.values():
            track.state = F @ track.state
            track.covariance = F @ track.covariance @ F.T + Q
            track.miss_count += 1

        # 3. Associate detections with tracks
        matched_track_ids = set()
        for det in detections:
            obs_id = det.obstacle_id
            z = np.array([det.measured_x, det.measured_y], dtype=float)
            R = det.covariance
            
            if obs_id in self.tracks:
                # Existing track: Kalman measurement update
                track = self.tracks[obs_id]
                y = z - (self.H @ track.state)
                S = self.H @ track.covariance @ self.H.T + R
                K = track.covariance @ self.H.T @ np.linalg.inv(S)
                
                track.state = track.state + K @ y
                I = np.eye(4)
                track.covariance = (I - K @ self.H) @ track.covariance
                track.last_update_time = current_time
                track.hit_count += 1
                track.miss_count = 0
                track.confirmed = True
                matched_track_ids.add(obs_id)
            else:
                # Initialize new track
                init_state = np.array([z[0], z[1], 0.0, 0.0], dtype=float)
                init_cov = np.diag([R[0, 0], R[1, 1], 1.0, 1.0])
                self.tracks[obs_id] = TrackedObstacle(
                    id=obs_id,
                    radius=det.radius,
                    state=init_state,
                    covariance=init_cov,
                    last_update_time=current_time,
                    confirmed=False,
                    hit_count=1,
                    miss_count=0,
                )
                matched_track_ids.add(obs_id)

        # 4. Prune stale tracks
        stale_ids = [tid for tid, trk in self.tracks.items() if trk.miss_count > self.max_miss_count]
        for tid in stale_ids:
            del self.tracks[tid]

        return self.get_tracks()
