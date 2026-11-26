"""Particle filter for online estimation of unknown thruster health parameters."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from resident_auv.sim.dynamics import AUV3DOFDynamics
from resident_auv.sim.thrusters import ThrusterSystem
from resident_auv.sim.sensors import SensorObservations


@dataclass
class ParticleFilterConfig:
    """Configuration parameters for thruster health particle filter."""
    num_particles: int = 300            # Population size N
    dim: int = 4                        # Number of unknown parameters (4 thrusters)
    init_mean: float = 0.95             # Prior mean effectiveness
    init_std: float = 0.08              # Prior spread around healthy belief
    jitter_std: float = 0.015           # Random-walk exploration noise per step
    resample_ratio: float = 0.50        # Resample when N_eff < ratio * N
    
    # Measurement noise standard deviations in body acceleration (accounting for current gusts and unmodeled flow)
    accel_meas_std_surge: float = 0.20  # Surge acceleration error std (m/s^2)
    accel_meas_std_sway: float = 0.20   # Sway acceleration error std (m/s^2)
    accel_meas_std_yaw: float = 0.10    # Yaw acceleration error std (rad/s^2)
    min_excitation_threshold: float = 1.0 # Minimum total commanded thrust (N) for belief update
    seed: int = 202


@dataclass
class HealthBelief:
    """Structured representation of estimated actuator health belief."""
    mean: np.ndarray                    # Posterior mean [th1, th2, th3, th4] in [0, 1]
    covariance: np.ndarray              # 4x4 covariance matrix
    percentile_05: np.ndarray           # 5th percentile (conservative lower bound)
    percentile_95: np.ndarray           # 95th percentile
    entropy: float                      # Posterior belief differential entropy
    effective_sample_size: float        # N_eff
    particles: np.ndarray               # Full particle array (N, 4) for visualization
    weights: np.ndarray                 # Normalized weights (N,)


class HealthParticleFilter:
    """Online particle filter estimating unknown thruster effectiveness vector theta in [0, 1]^4.

    Enforces strict information separation: receives only commanded control vector u
    and noisy sensor observations (accelerations, velocities, heading).
    """

    def __init__(
        self,
        dynamics: AUV3DOFDynamics | None = None,
        thrusters: ThrusterSystem | None = None,
        config: ParticleFilterConfig | None = None,
    ):
        self.dynamics = dynamics or AUV3DOFDynamics()
        self.thrusters = thrusters or ThrusterSystem()
        self.config = config or ParticleFilterConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.N = self.config.num_particles
        self.dim = self.config.dim
        
        # Initialize particles around healthy prior with slight uncertainty
        raw_particles = self.rng.normal(
            loc=self.config.init_mean,
            scale=self.config.init_std,
            size=(self.N, self.dim),
        )
        self.particles = np.clip(raw_particles, 0.05, 1.0)
        self.weights = np.ones(self.N, dtype=float) / float(self.N)
        
        # Precompute inverted measurement covariance matrix R_inv
        cov_diag = np.array([
            self.config.accel_meas_std_surge**2,
            self.config.accel_meas_std_sway**2,
            self.config.accel_meas_std_yaw**2,
        ], dtype=float)
        self._R_inv = np.diag(1.0 / cov_diag)
        self._log_det_R = float(np.sum(np.log(cov_diag)))
        
        # Cached current health belief
        self._belief = self._compute_belief()

    @property
    def current_belief(self) -> HealthBelief:
        """Get the latest posterior health belief."""
        return self._belief

    def update(
        self,
        observations: SensorObservations,
        estimated_current: np.ndarray,
        dt: float,
    ) -> HealthBelief:
        """Perform predict, likelihood weighting, resampling, and belief update."""
        u_cmd = observations.commanded_u
        meas_accel = observations.measured_accel
        meas_vel = observations.measured_vel
        psi = observations.measured_pose[2]
        
        # 1. Prediction & Likelihood weighting
        total_effort = float(np.sum(np.abs(u_cmd)))
        
        # Only update weights if there is sufficient dynamic excitation
        if total_effort >= self.config.min_excitation_threshold:
            # Predict hydrodynamics
            nu_c = self.dynamics.current_in_body(estimated_current, psi)
            nu_r = meas_vel - nu_c
            c_mat = self.dynamics.coriolis_matrix(nu_r)
            d_mat = self.dynamics.damping_matrix(nu_r)
            hydro_damping = c_mat @ nu_r + d_mat @ nu_r
            
            # Predict acceleration for all particles vectorized
            # Thruster wrench for each particle: tau_p = B @ diag(theta_p) @ u
            # shape of self.particles: (N, 4)
            # theta_p * u_cmd: (N, 4)
            eff_u = self.particles * u_cmd  # (N, 4)
            tau_pred = (self.thrusters.allocation_matrix @ eff_u.T).T  # (N, 3)
            
            # Acceleration: nu_dot_pred = M_inv @ (tau_pred - hydro_damping)
            rhs = tau_pred - hydro_damping  # (N, 3)
            accel_pred = (self.dynamics.inv_mass_matrix @ rhs.T).T  # (N, 3)
            
            # Residual: y_meas - accel_pred
            residuals = meas_accel - accel_pred  # (N, 3)
            
            # Gaussian log-likelihood: -0.5 * res @ R_inv @ res
            # Vectorized quadratic form: sum_k (res_k^2 * R_inv_kk)
            mahalanobis_sq = np.sum(residuals * (residuals @ self._R_inv), axis=1)  # (N,)
            log_likelihoods = -0.5 * mahalanobis_sq
            
            # Soft clamp to avoid extreme single-step weight collapse
            log_likelihoods = np.clip(log_likelihoods, -50.0, 0.0)
            
            # Multiply prior weights by likelihood in log space
            log_weights = np.log(self.weights + 1e-300) + log_likelihoods
            
            # Safe log-sum-exp normalization
            max_log_w = np.max(log_weights)
            unnorm_weights = np.exp(log_weights - max_log_w)
            sum_w = np.sum(unnorm_weights)
            if sum_w > 0.0 and np.isfinite(sum_w):
                self.weights = unnorm_weights / sum_w
            else:
                self.weights = np.ones(self.N, dtype=float) / self.N

        # 2. Compute effective sample size N_eff
        n_eff = 1.0 / np.sum(self.weights**2)
        
        # 3. Resample if N_eff falls below threshold
        if n_eff < self.config.resample_ratio * self.N:
            self._systematic_resample()

        # 4. Add random-walk jitter (drift tracking and diversity preservation)
        jitter = self.rng.normal(0.0, self.config.jitter_std, size=self.particles.shape)
        self.particles = np.clip(self.particles + jitter, 0.05, 1.0)
        
        # 5. Compute updated posterior statistics
        self._belief = self._compute_belief()
        return self._belief

    def _systematic_resample(self) -> None:
        """Systematic low-variance resampling algorithm."""
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0  # Avoid numerical rounding issues
        
        u0 = self.rng.uniform(0.0, 1.0 / self.N)
        u_points = u0 + np.arange(self.N) / float(self.N)
        
        idx = np.searchsorted(cdf, u_points)
        idx = np.clip(idx, 0, self.N - 1)
        
        self.particles = self.particles[idx].copy()
        self.weights = np.ones(self.N, dtype=float) / float(self.N)

    def _compute_belief(self) -> HealthBelief:
        """Compute mean, covariance, percentiles, and entropy from weighted particles."""
        # Weighted mean
        mean = np.sum(self.particles * self.weights[:, None], axis=0)
        mean = np.clip(mean, 0.05, 1.0)
        
        # Weighted covariance
        diff = self.particles - mean
        cov = (diff.T * self.weights) @ diff  # 4x4
        # Add small regularization to avoid singular covariance
        cov += np.eye(self.dim) * 1e-6
        
        # Percentiles (weighted or empirical from resampled particles)
        p05 = np.percentile(self.particles, 5, axis=0)
        p95 = np.percentile(self.particles, 95, axis=0)
        
        # Differential entropy approximation: 0.5 * ln((2*pi*e)^k * |Sigma|)
        sign, logdet = np.linalg.slogdet(cov)
        if sign > 0:
            entropy = 0.5 * (self.dim * (1.0 + np.log(2.0 * np.pi)) + logdet)
        else:
            entropy = float(np.sum(np.log(np.diag(cov) + 1e-6)))

        n_eff = 1.0 / float(np.sum(self.weights**2))
        
        return HealthBelief(
            mean=mean,
            covariance=cov,
            percentile_05=p05,
            percentile_95=p95,
            entropy=float(entropy),
            effective_sample_size=float(n_eff),
            particles=self.particles.copy(),
            weights=self.weights.copy(),
        )
