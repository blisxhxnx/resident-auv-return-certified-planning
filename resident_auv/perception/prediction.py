"""Prediction of future obstacle trajectories with expanding uncertainty tubes."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .tracker import TrackedObstacle


@dataclass
class PredictedTrajectoryTube:
    """Predicted trajectory and growing spatial uncertainty tube for an obstacle."""
    obstacle_id: str
    radius_base: float                  # Bounding obstacle physical radius (m)
    timestamps: np.ndarray              # Array of future times (N_steps,)
    positions: np.ndarray               # Array of future predicted positions (N_steps, 2)
    tube_radii: np.ndarray              # Total effective radius (base + 2*sigma uncertainty) (N_steps,)

    def get_predicted_disk_at_step(self, step_idx: int) -> tuple[np.ndarray, float]:
        """Return (position_2d, effective_radius) at horizon step index."""
        idx = min(step_idx, len(self.timestamps) - 1)
        return self.positions[idx], self.tube_radii[idx]


class ObstaclePredictor:
    """Projects tracked obstacle states forward in time and computes uncertainty tube bounds."""

    def __init__(self, process_accel_std: float = 0.15, confidence_sigma: float = 2.0):
        self.process_accel_std = process_accel_std
        self.confidence_sigma = confidence_sigma

    def predict_obstacle_tube(
        self,
        obstacle: TrackedObstacle,
        horizon_steps: int,
        dt: float,
        start_time: float,
    ) -> PredictedTrajectoryTube:
        """Propagate obstacle track state and covariance forward over the planning horizon."""
        positions = np.zeros((horizon_steps, 2), dtype=float)
        tube_radii = np.zeros(horizon_steps, dtype=float)
        timestamps = np.zeros(horizon_steps, dtype=float)
        
        # State transition and process noise for prediction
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
        
        curr_state = obstacle.state.copy()
        curr_cov = obstacle.covariance.copy()
        curr_t = start_time
        
        for k in range(horizon_steps):
            timestamps[k] = curr_t
            positions[k] = curr_state[:2]
            
            # Position covariance eigenvalues
            pos_cov = curr_cov[:2, :2]
            eigvals = np.linalg.eigvalsh(pos_cov)
            max_eig = max(float(np.max(eigvals)), 1e-4)
            uncertainty_growth = self.confidence_sigma * np.sqrt(max_eig)
            
            # Effective collision tube radius = physical radius + prediction uncertainty
            tube_radii[k] = obstacle.radius + uncertainty_growth
            
            # Step forward
            curr_state = F @ curr_state
            curr_cov = F @ curr_cov @ F.T + Q
            curr_t += dt
            
        return PredictedTrajectoryTube(
            obstacle_id=obstacle.id,
            radius_base=obstacle.radius,
            timestamps=timestamps,
            positions=positions,
            tube_radii=tube_radii,
        )

    def predict_all(
        self,
        obstacles: list[TrackedObstacle],
        horizon_steps: int,
        dt: float,
        start_time: float,
    ) -> list[PredictedTrajectoryTube]:
        """Predict trajectory tubes for all tracked obstacles."""
        return [
            self.predict_obstacle_tube(obs, horizon_steps, dt, start_time)
            for obs in obstacles
        ]
