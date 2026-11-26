"""Sensor models providing noisy observations to the perception and estimation layers."""

from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
from .dynamics import AUVState
from .obstacles import DynamicObstacle


@dataclass
class SensorConfig:
    """Noise statistics and operational limits for onboard AUV sensors."""
    # IMU / DVL noise standard deviations
    accel_noise_std: float = 0.04       # Linear acceleration noise (m/s^2)
    gyro_noise_std: float = 0.015       # Angular acceleration / yaw rate noise (rad/s^2)
    vel_noise_std: float = 0.02         # Velocity noise (m/s)
    pose_noise_std: float = 0.05        # Position noise (m)
    heading_noise_std: float = 0.02     # Heading noise (rad)
    
    # Forward-Looking Sonar / Perception noise & range
    sonar_max_range: float = 25.0       # Maximum sonar detection range (m)
    sonar_fov_rad: float = 2.0 * np.pi  # Full 360-deg acoustic coverage or forward cone
    sonar_range_noise_std: float = 0.15 # Sonar range measurement error (m)
    sonar_bearing_noise_std: float = 0.03 # Sonar bearing measurement error (rad)
    
    seed: int = 101


@dataclass
class ObstacleDetection:
    """A noisy acoustic/visual detection of a dynamic obstacle."""
    obstacle_id: str
    measured_x: float          # Measured inertial position X (m)
    measured_y: float          # Measured inertial position Y (m)
    range_m: float             # Relative range (m)
    bearing_rad: float         # Relative bearing in body frame (rad)
    radius: float              # Estimated obstacle bounding radius (m)
    timestamp: float           # Time of measurement (s)
    covariance: np.ndarray     # 2x2 measurement covariance matrix in inertial frame


@dataclass
class SensorObservations:
    """All noisy sensor observations available to the vehicle brain at time t."""
    timestamp: float
    measured_pose: np.ndarray          # [x, y, psi] with noise
    measured_vel: np.ndarray           # [u, v, r] body velocity with noise
    measured_accel: np.ndarray         # [udot, vdot, rdot] body acceleration with noise
    commanded_u: np.ndarray            # Commanded thruster vector u (known to brain)
    obstacle_detections: list[ObstacleDetection] = field(default_factory=list)


class SensorSuite:
    """Simulates physical sensor measurements with realistic Gaussian noise."""

    def __init__(self, config: SensorConfig | None = None):
        self.config = config or SensorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        # Nominal (healthy) configuration, kept so that live sensor faults can be reverted
        self.nominal_config = self.config
        self.sonar_degraded = False
        self.nav_degraded = False

    def set_degradation(
        self,
        sonar_range_factor: float = 1.0,
        sonar_noise_factor: float = 1.0,
        nav_noise_factor: float = 1.0,
    ) -> None:
        """Simulator-side sensor fault: shrink sonar range / inflate noise standard deviations.

        sonar_*: forward-looking sonar (obstacle detections -> tracker -> tubes, MPC, certificate)
        nav_*  : DVL / IMU / position-fix noise (-> particle filter, disturbance estimator, control)
        """
        n = self.nominal_config
        self.config = replace(
            n,
            sonar_max_range=n.sonar_max_range * float(sonar_range_factor),
            sonar_range_noise_std=n.sonar_range_noise_std * float(sonar_noise_factor),
            sonar_bearing_noise_std=n.sonar_bearing_noise_std * float(sonar_noise_factor),
            accel_noise_std=n.accel_noise_std * float(nav_noise_factor),
            gyro_noise_std=n.gyro_noise_std * float(nav_noise_factor),
            vel_noise_std=n.vel_noise_std * float(nav_noise_factor),
            pose_noise_std=n.pose_noise_std * float(nav_noise_factor),
            heading_noise_std=n.heading_noise_std * float(nav_noise_factor),
        )
        self.sonar_degraded = sonar_range_factor < 1.0 or sonar_noise_factor > 1.0
        self.nav_degraded = nav_noise_factor > 1.0

    def measure(
        self,
        true_state: AUVState,
        u_cmd: np.ndarray,
        dynamic_obstacles: list[DynamicObstacle],
        current_time: float,
    ) -> SensorObservations:
        """Generate noisy sensor observations from true simulation state."""
        # 1. IMU / DVL Noisy measurements
        pos_noise = self.rng.normal(0.0, self.config.pose_noise_std, 2)
        heading_noise = self.rng.normal(0.0, self.config.heading_noise_std)
        meas_pose = np.array([
            true_state.x + pos_noise[0],
            true_state.y + pos_noise[1],
            (true_state.psi + heading_noise + np.pi) % (2.0 * np.pi) - np.pi,
        ], dtype=float)

        vel_noise = self.rng.normal(0.0, self.config.vel_noise_std, 3)
        meas_vel = true_state.velocity() + vel_noise

        acc_noise = np.array([
            self.rng.normal(0.0, self.config.accel_noise_std),
            self.rng.normal(0.0, self.config.accel_noise_std),
            self.rng.normal(0.0, self.config.gyro_noise_std),
        ], dtype=float)
        meas_accel = true_state.acceleration() + acc_noise

        # 2. Sonar obstacle detections
        detections: list[ObstacleDetection] = []
        for obs in dynamic_obstacles:
            if current_time < obs.active_from:
                continue

            dx = obs.x - true_state.x
            dy = obs.y - true_state.y
            dist = float(np.hypot(dx, dy))

            if dist <= self.config.sonar_max_range:
                # Polar coordinates in body frame
                inertial_bearing = np.arctan2(dy, dx)
                body_bearing = (inertial_bearing - true_state.psi + np.pi) % (2.0 * np.pi) - np.pi
                
                # Check FOV
                if abs(body_bearing) <= 0.5 * self.config.sonar_fov_rad:
                    noisy_range = max(0.1, dist + self.rng.normal(0.0, self.config.sonar_range_noise_std))
                    noisy_bearing = body_bearing + self.rng.normal(0.0, self.config.sonar_bearing_noise_std)
                    
                    # Convert noisy measurement back to inertial frame
                    meas_inertial_bearing = meas_pose[2] + noisy_bearing
                    meas_x = meas_pose[0] + noisy_range * np.cos(meas_inertial_bearing)
                    meas_y = meas_pose[1] + noisy_range * np.sin(meas_inertial_bearing)
                    
                    # Measurement covariance matrix
                    cov = np.diag([
                        self.config.sonar_range_noise_std**2 + self.config.pose_noise_std**2,
                        self.config.sonar_range_noise_std**2 + self.config.pose_noise_std**2,
                    ])
                    
                    detections.append(ObstacleDetection(
                        obstacle_id=obs.id,
                        measured_x=meas_x,
                        measured_y=meas_y,
                        range_m=noisy_range,
                        bearing_rad=noisy_bearing,
                        radius=obs.radius,
                        timestamp=current_time,
                        covariance=cov,
                    ))

        return SensorObservations(
            timestamp=current_time,
            measured_pose=meas_pose,
            measured_vel=meas_vel,
            measured_accel=meas_accel,
            commanded_u=u_cmd.copy(),
            obstacle_detections=detections,
        )
