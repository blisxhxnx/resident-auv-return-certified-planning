"""Master subsea simulation world integrating dynamics, environment, and fault injection."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from .dynamics import AUV3DOFDynamics, AUVState
from .thrusters import ThrusterSystem, ThrusterConfig
from .currents import CurrentField, CurrentConfig
from .battery import BatterySystem, BatteryConfig
from .obstacles import DynamicObstacle, StaticStructure, ObstacleWorld
from .sensors import SensorSuite, SensorConfig, SensorObservations


@dataclass
class SimulationConfig:
    """Master simulation configuration parameters."""
    dt: float = 0.1                     # Simulation timestep (s)
    total_time: float = 120.0           # Maximum simulation duration (s)
    seed: int = 42                      # Master random seed
    
    # Initial conditions
    init_x: float = 2.0                 # Starting X (near dock)
    init_y: float = 2.0                 # Starting Y (near dock)
    init_psi: float = 0.0               # Starting heading (rad)
    
    # Docking station location
    dock_x: float = 0.0                 # Dock X (m)
    dock_y: float = 0.0                 # Dock Y (m)
    dock_radius: float = 1.0            # Dock capture radius (m)
    
    # Inspection waypoints along subsea infrastructure
    waypoints: list[tuple[float, float]] = field(
        default_factory=lambda: [
            (10.0, 5.0),
            (25.0, 10.0),
            (40.0, 12.0),
            (50.0, 8.0),
        ]
    )
    
    # Subsea structures
    structures: list[tuple[float, float, float, str]] = field(
        default_factory=lambda: [
            (20.0, 8.0, 1.8, "wellhead"),
            (35.0, 11.0, 1.5, "manifold"),
        ]
    )
    
    # Pipeline path (represented as polyline waypoints)
    pipeline_points: list[tuple[float, float]] = field(
        default_factory=lambda: [
            (0.0, 4.0),
            (15.0, 6.0),
            (30.0, 11.0),
            (55.0, 10.0),
        ]
    )
    
    # Fault injection settings (SIMULATOR ONLY)
    fault_type: str = "none"            # "none", "abrupt", "gradual", "ambiguous"
    fault_time: float = 30.0            # Onset time of fault (s)
    fault_thruster: int = 2             # 0-indexed thruster (Thruster 3 is index 2)
    fault_severity: float = 0.5         # Remaining effectiveness (0.5 = 50% loss)
    fouling_rate: float = 0.015         # Rate of decay per second for gradual fouling
    ambiguous_thruster_2: int = 0       # Second candidate for ambiguous fault


class SubseaWorld:
    """Subsea simulation environment executing physics, disturbances, and sensor generation."""

    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        
        # Sub-systems
        self.dynamics = AUV3DOFDynamics()
        self.thrusters = ThrusterSystem()
        self.currents = CurrentField(CurrentConfig(seed=self.config.seed))
        self.battery = BatterySystem()
        self.obstacles = ObstacleWorld()
        self.sensors = SensorSuite(SensorConfig(seed=self.config.seed + 1))
        
        # Add static structures
        for sx, sy, s_rad, s_type in self.config.structures:
            self.obstacles.add_static_structure(StaticStructure(
                id=f"{s_type}_{sx}_{sy}",
                x=sx,
                y=sy,
                radius=s_rad,
                structure_type=s_type,
            ))
            # Structures generate downstream wakes
            self.currents.add_wake_structure(sx, sy, s_rad)
            
        # Add dock as static structure
        self.obstacles.add_static_structure(StaticStructure(
            id="docking_station",
            x=self.config.dock_x,
            y=self.config.dock_y,
            radius=self.config.dock_radius,
            structure_type="dock",
        ))
        
        # State variables
        self.current_time: float = 0.0
        self.step_count: int = 0
        self.state = AUVState(
            x=self.config.init_x,
            y=self.config.init_y,
            psi=self.config.init_psi,
        )
        self.last_u_cmd = np.zeros(self.thrusters.num_thrusters)
        self.collision_occurred = False
        self.collision_id = ""
        self.min_clearance_recorded = float("inf")

    def reset(self) -> None:
        """Reset simulation to initial state."""
        self.current_time = 0.0
        self.step_count = 0
        self.state = AUVState(
            x=self.config.init_x,
            y=self.config.init_y,
            psi=self.config.init_psi,
        )
        self.last_u_cmd = np.zeros(self.thrusters.num_thrusters)
        self.thrusters.set_true_health(np.ones(self.thrusters.num_thrusters))
        self.battery.reset()
        self.collision_occurred = False
        self.collision_id = ""
        self.min_clearance_recorded = float("inf")

    def schedule_actuator_fault(
        self,
        thruster: int,
        severity: float,
        profile: str = "abrupt",
        onset_time: float | None = None,
        fouling_rate: float | None = None,
    ) -> None:
        """(Re)configure the simulator's hidden actuator fault (ground truth side only)."""
        self.thrusters.set_true_health(np.ones(self.thrusters.num_thrusters))
        self.config.fault_type = str(profile)
        self.config.fault_thruster = int(thruster)
        self.config.fault_severity = float(severity)
        self.config.fault_time = float(self.current_time if onset_time is None else onset_time)
        if fouling_rate is not None:
            self.config.fouling_rate = float(fouling_rate)

    def clear_actuator_fault(self) -> None:
        """Remove the actuator fault (e.g. entangled debris freed) and restore full effectiveness."""
        self.config.fault_type = "none"
        self.thrusters.set_true_health(np.ones(self.thrusters.num_thrusters))

    def _apply_fault_injection(self) -> None:
        """Update true actuator health based on configured fault schedule."""
        if self.config.fault_type == "none" or self.current_time < self.config.fault_time:
            return

        t_elapsed = self.current_time - self.config.fault_time
        th = self.thrusters.true_health

        if self.config.fault_type == "abrupt":
            th[self.config.fault_thruster] = self.config.fault_severity
        elif self.config.fault_type == "gradual":
            decay = self.config.fouling_rate * t_elapsed
            th[self.config.fault_thruster] = max(self.config.fault_severity, 1.0 - decay)
        elif self.config.fault_type == "ambiguous":
            # Degrade both candidate thrusters partially or one with unknown signature
            th[self.config.fault_thruster] = self.config.fault_severity
            th[self.config.ambiguous_thruster_2] = 0.75

        self.thrusters.set_true_health(th)

    def step(self, u_cmd: np.ndarray) -> SensorObservations:
        """Execute one simulation physics step forward by dt.

        Args:
            u_cmd: Commanded thruster input vector [u1, u2, u3, u4]

        Returns:
            Noisy sensor observations for the vehicle perception/estimation layer.
        """
        dt = self.config.dt
        self.last_u_cmd = u_cmd.copy()
        
        # 1. Update fault injection
        self._apply_fault_injection()
        
        # 2. Update environmental currents and gusts
        self.currents.step(dt)
        local_current = self.currents.get_current(self.state.x, self.state.y)
        
        # 3. Propagate dynamic obstacles
        self.obstacles.step(dt, self.current_time)
        
        # 4. Compute physical forces
        tau_thrust = self.thrusters.compute_actual_wrench(u_cmd)
        
        # 5. Integrate vehicle dynamics (RK4)
        self.state = self.dynamics.step_rk4(
            state=self.state,
            tau_thrust=tau_thrust,
            current_inertial=local_current,
            dt=dt,
        )
        
        # 6. Step battery consumption
        self.battery.step(u_cmd, dt)
        
        # 7. Check collisions
        is_col, col_id, clearance = self.obstacles.check_collision(
            self.state.x, self.state.y, self.dynamics.radius, current_time=self.current_time
        )
        if is_col and not self.collision_occurred:
            self.collision_occurred = True
            self.collision_id = col_id
        if clearance < self.min_clearance_recorded:
            self.min_clearance_recorded = clearance
            
        # 8. Advance time
        self.current_time += dt
        self.step_count += 1
        
        # 9. Return noisy sensor readings (strict separation: never returns true health or future paths)
        return self.sensors.measure(
            true_state=self.state,
            u_cmd=u_cmd,
            dynamic_obstacles=self.obstacles.dynamic_obstacles,
            current_time=self.current_time,
        )
