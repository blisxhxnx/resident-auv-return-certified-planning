"""Health-estimator comparison: proposed particle filter vs. standard alternatives.

Method (fair, open-loop replay):
  1. Run each fault scenario in closed loop with the proposed planner and record, at every
     planner step, exactly what the health estimator receives: (SensorObservations,
     estimated current, dt) plus the simulator ground-truth health (evaluation only).
  2. Replay the *identical* input stream through every estimator. No estimator ever sees
     ground truth; it is used only to score the outputs afterwards.

Estimators compared
  - Proposed PF   : resident_auv.health.particle_filter.HealthParticleFilter (unchanged)
  - Bootstrap PF  : textbook SIR particle filter - same particles/likelihood/jitter, but
                    resamples every step and has no excitation gating or likelihood clamp
  - Kalman filter : random-walk parameter KF. The acceleration model is linear in theta,
                    so an EKF or UKF reduce exactly to this filter.
  - RLS           : recursive least squares with exponential forgetting (classic adaptive
                    parameter identification)

Usage:  python -m resident_auv.experiments.filter_comparison [--seeds 5]
Outputs: results/filter_comparison/{filter_comparison.png, filter_metrics.csv, filter_summary.csv}
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from dataclasses import dataclass

import numpy as np

from resident_auv.health.particle_filter import HealthParticleFilter, ParticleFilterConfig
from resident_auv.sim.dynamics import AUV3DOFDynamics
from resident_auv.sim.thrusters import ThrusterSystem

Z05 = 1.6448536  # standard-normal 95% quantile
SCEN_DIR = os.path.join(os.path.dirname(__file__), "scenarios")
SCENARIOS = {
    "S1 abrupt (T3 to 50%)": "s1_thruster_failure.yaml",
    "S2 ambiguous (T3 55%, T1 75%)": "s2_ambiguous_fault.yaml",
    "S3 abrupt (T4 to 60%)": "s3_blocked_dock.yaml",
    "S4 gradual fouling (T3 to 35%)": "s4_progressive_fouling.yaml",
    "S5 abrupt (T3 to 50%)": "s5_multiple_obstacles.yaml",
}


# --------------------------------------------------------------------------------------
# 1. Recording
# --------------------------------------------------------------------------------------
@dataclass
class Stream:
    scenario: str
    seed: int
    onset: float
    primary: int
    times: np.ndarray
    true_health: np.ndarray            # (T, 4) - evaluation only
    inputs: list                       # [(obs, est_current, dt)] - what the estimator sees


def record_stream(label: str, yaml_name: str, seed: int) -> Stream:
    from resident_auv.experiments.run_scenario import ScenarioRunner

    inputs: list = []
    original_update = HealthParticleFilter.update

    def recording_update(self, observations, estimated_current, dt):
        inputs.append((copy.deepcopy(observations), np.array(estimated_current, dtype=float), float(dt)))
        return original_update(self, observations, estimated_current, dt)

    HealthParticleFilter.update = recording_update
    try:
        path = os.path.join(SCEN_DIR, yaml_name)
        log = ScenarioRunner.run(path, method="proposed", override_seed=seed)
        _, cfg = ScenarioRunner.load_scenario_yaml(path)
    finally:
        HealthParticleFilter.update = original_update

    assert len(inputs) == len(log.times), "estimator calls and log steps must align"
    return Stream(label, seed, cfg.fault_time, cfg.fault_thruster,
                  np.array(log.times), np.array(log.true_health), inputs)


# --------------------------------------------------------------------------------------
# 2. Estimators (common interface: step(obs, cur, dt) -> (mean, p05, p95))
# --------------------------------------------------------------------------------------
class _Model:
    """Shared measurement model: a_meas = H(u) theta - M^-1 (C+D) nu_r."""

    def __init__(self):
        self.dyn = AUV3DOFDynamics()
        self.thr = ThrusterSystem()
        cfg = ParticleFilterConfig()
        self.R = np.diag([cfg.accel_meas_std_surge**2, cfg.accel_meas_std_sway**2, cfg.accel_meas_std_yaw**2])
        self.R_inv = np.linalg.inv(self.R)
        self.cfg = cfg

    def linearise(self, obs, cur):
        nu_c = self.dyn.current_in_body(cur, obs.measured_pose[2])
        nu_r = obs.measured_vel - nu_c
        hydro = self.dyn.coriolis_matrix(nu_r) @ nu_r + self.dyn.damping_matrix(nu_r) @ nu_r
        Minv = self.dyn.inv_mass_matrix
        H = Minv @ self.thr.allocation_matrix @ np.diag(obs.commanded_u)   # (3, 4)
        y = obs.measured_accel + Minv @ hydro                               # (3,)
        return H, y


class ProposedPF:
    name = "Proposed PF (ours)"

    def __init__(self, seed):
        self.pf = HealthParticleFilter(config=ParticleFilterConfig(seed=seed))

    def step(self, obs, cur, dt):
        b = self.pf.update(obs, cur, dt)
        return b.mean, b.percentile_05, b.percentile_95


class BootstrapPF(_Model):
    """Textbook SIR: weight -> multinomial resample every step -> jitter."""
    name = "Bootstrap PF (standard SIR)"

    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.p = np.clip(self.rng.normal(c.init_mean, c.init_std, (c.num_particles, 4)), 0.05, 1.0)

    def step(self, obs, cur, dt):
        H, y = self.linearise(obs, cur)
        res = y - self.p @ H.T
        logl = -0.5 * np.sum(res * (res @ self.R_inv), axis=1)
        w = np.exp(logl - logl.max())
        w /= w.sum()
        idx = self.rng.choice(len(self.p), size=len(self.p), p=w)
        self.p = np.clip(self.p[idx] + self.rng.normal(0, self.cfg.jitter_std, self.p.shape), 0.05, 1.0)
        return self.p.mean(0), np.percentile(self.p, 5, 0), np.percentile(self.p, 95, 0)


class KalmanFilter(_Model):
    """Random-walk parameter KF (== EKF == UKF here, because the model is linear in theta)."""
    name = "Kalman filter (EKF/UKF)"

    def __init__(self, seed):
        super().__init__()
        c = self.cfg
        self.x = np.full(4, c.init_mean)
        self.P = np.eye(4) * c.init_std**2
        self.Q = np.eye(4) * c.jitter_std**2      # same process noise as the PF jitter

    def step(self, obs, cur, dt):
        H, y = self.linearise(obs, cur)
        self.P = self.P + self.Q
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (y - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.x = np.clip(self.x, 0.05, 1.0)
        sd = np.sqrt(np.maximum(np.diag(self.P), 0))
        return self.x.copy(), self.x - Z05 * sd, self.x + Z05 * sd


class RLS(_Model):
    """Weighted recursive least squares with forgetting factor lambda."""
    name = "RLS (forgetting 0.98)"

    def __init__(self, seed, lam=0.98):
        super().__init__()
        self.lam = lam
        self.x = np.full(4, self.cfg.init_mean)
        self.P = np.eye(4) * self.cfg.init_std**2

    def step(self, obs, cur, dt):
        H, y = self.linearise(obs, cur)
        Pp = self.P / self.lam
        K = Pp @ H.T @ np.linalg.inv(H @ Pp @ H.T + self.R)
        self.x = np.clip(self.x + K @ (y - H @ self.x), 0.05, 1.0)
        self.P = (np.eye(4) - K @ H) @ Pp
        sd = np.sqrt(np.maximum(np.diag(self.P), 0))
        return self.x.copy(), self.x - Z05 * sd, self.x + Z05 * sd


ESTIMATORS = [ProposedPF, BootstrapPF, KalmanFilter, RLS]


# --------------------------------------------------------------------------------------
# 3. Replay + metrics
# --------------------------------------------------------------------------------------
def replay(stream: Stream, est_cls, seed: int):
    est = est_cls(seed)
    T = len(stream.inputs)
    mean, lo, hi = np.zeros((T, 4)), np.zeros((T, 4)), np.zeros((T, 4))
    t0 = time.perf_counter()
    for k, (obs, cur, dt) in enumerate(stream.inputs):
        mean[k], lo[k], hi[k] = est.step(obs, cur, dt)
    ms = (time.perf_counter() - t0) / T * 1e3
    return mean, lo, hi, ms


def metrics(stream: Stream, mean, lo, hi, ms) -> dict:
    t, th = stream.times, stream.true_health
    j = stream.primary
    post = t >= stream.onset
    err = mean - th

    # Convergence time: first time after onset the faulty thruster estimate stays within
    # 0.10 of the truth for 3 consecutive seconds.
    within = np.abs(err[:, j]) <= 0.10
    hold = int(round(3.0 / np.median(np.diff(t))))
    conv = np.nan
    idx = np.where(post)[0]
    for k in idx:
        if k + hold <= len(t) and within[k:k + hold].all():
            conv = t[k] - stream.onset
            break

    healthy = th >= 0.99
    return {
        "rmse_all": float(np.sqrt(np.mean(err**2))),
        "rmse_faulty_post": float(np.sqrt(np.mean(err[post, j] ** 2))),
        "convergence_s": float(conv),
        "false_alarm_pct": float(100 * np.mean(mean[healthy] < 0.80)),
        "lower_bound_coverage_pct": float(100 * np.mean(lo <= th + 1e-9)),
        "invalid_bound_pct": float(100 * np.mean((lo < 0.0) | (hi > 1.0))),
        "ms_per_update": float(ms),
    }


# --------------------------------------------------------------------------------------
# 4. Plot
# --------------------------------------------------------------------------------------
COLORS = {  # validated categorical slots 1-4 (light mode), fixed order
    ProposedPF.name: "#257de0",
    BootstrapPF.name: "#f47230",
    KalmanFilter.name: "#00b894",
    RLS.name: "#f2a600",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def plot(example_runs, summary, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })
    names = [e.name for e in ESTIMATORS]
    short = ["Ours\n(PF)", "Standard\nPF", "Kalman\n(EKF/UKF)", "RLS"]
    runs = {s.scenario.split(" (")[0]: (s, r) for s, r in example_runs}

    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.5, wspace=0.24)

    # ---- Row 1, panels A & B: faulty-thruster estimate vs truth (all filters track alike)
    for c, key in enumerate(["S1 abrupt", "S4 gradual fouling"]):
        stream, results = runs[key]
        j = stream.primary
        ax = fig.add_subplot(gs[0, c])
        for n in names:
            ax.plot(stream.times, results[n][0][:, j], color=COLORS[n], lw=1.8, label=n)
        ax.plot(stream.times, stream.true_health[:, j], color=INK, lw=1.8, ls="--", label="True health")
        ax.axvline(stream.onset, color=INK2, lw=0.8, ls=":")
        ax.text(stream.onset + 1, 0.04, "fault starts", color=INK2, fontsize=8.5)
        ax.set_ylim(0.0, 1.1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("thruster health θ")
        ax.set_title(f"{'AB'[c]}. {key}: thruster T{j + 1} estimate\nall four filters track the fault about equally well",
                     color=INK, loc="left", fontsize=10.5)
        if c == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    # ---- Row 1, panel C: 90% health bounds, ours vs Kalman, on a healthy thruster
    stream, results = runs["S1 abrupt"]
    j = next(i for i in range(4) if i != stream.primary)
    ax = fig.add_subplot(gs[0, 2])
    ax.axhspan(1.0, 1.5, color="#ec4647", alpha=0.08, lw=0)
    ax.axhspan(-0.5, 0.0, color="#ec4647", alpha=0.08, lw=0)
    ax.text(stream.times[-1], 1.36, "impossible: health > 100%", ha="right", color="#b52c2d", fontsize=8.5)
    _, klo, khi, _ = results[KalmanFilter.name]
    _, plo, phi, _ = results[ProposedPF.name]
    ax.fill_between(stream.times, klo[:, j], khi[:, j], color=COLORS[KalmanFilter.name], alpha=0.30, lw=0)
    ax.fill_between(stream.times, plo[:, j], phi[:, j], color=COLORS[ProposedPF.name], alpha=0.45, lw=0)
    ax.plot(stream.times, stream.true_health[:, j], color=INK, lw=1.6, ls="--")
    ax.axhline(1.0, color="#b52c2d", lw=1)
    ax.set_ylim(0.4, 1.45)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("thruster health θ")
    ax.set_title(f"C. Uncertainty bounds, S1 healthy thruster T{j + 1}\nKalman's bound keeps leaving the physical range",
                 color=INK, loc="left", fontsize=10.5)
    ax.legend(handles=[Patch(color=COLORS[ProposedPF.name], alpha=0.45, label="Ours: 5th-95th percentile"),
                       Patch(color=COLORS[KalmanFilter.name], alpha=0.30, label="Kalman: mean ± 1.645σ")],
              loc="lower left", frameon=False, fontsize=8.5)

    # ---- Row 2: aggregate metrics, mean ± std over all scenarios x seeds
    panels = [
        ("rmse_all", "D. Estimation error (RMSE), lower is better\nall within each other's error bars: a tie", "{:.3f}"),
        ("convergence_s", "E. Time to lock onto the fault (s), lower is better\nPF and Kalman tie, RLS is slower", "{:.1f}"),
        ("invalid_bound_pct", "F. Time with physically impossible bounds (%)\nonly the particle filters stay inside [0, 1]", "{:.0f}%"),
    ]
    x = np.arange(len(names))
    for c, (key, title, fmt) in enumerate(panels):
        ax = fig.add_subplot(gs[1, c])
        m = np.array([summary[n][key][0] for n in names])
        s = np.nan_to_num(np.array([summary[n][key][1] for n in names]))
        ax.bar(x, m, width=0.6, color=[COLORS[n] for n in names], edgecolor="white", linewidth=2,
               yerr=s if key != "invalid_bound_pct" else None, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        top = (m + s).max()
        for xi, mi, si in zip(x, m, s):
            ytxt = mi + (si if key != "invalid_bound_pct" else 0) + top * 0.025
            ax.text(xi, ytxt, fmt.format(mi), ha="center", va="bottom", color=INK, fontsize=9.5,
                    fontweight="bold" if key == "invalid_bound_pct" else "normal")
        ax.set_ylim(0, top * 1.18)
        ax.set_xticks(x, short)
        ax.set_title(title, color=INK, loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)

    fig.suptitle("Why a particle filter for thruster-health estimation: same accuracy as Kalman/RLS, "
                 "but the only method whose health bounds are always physically valid",
                 x=0.06, ha="left", y=0.995, fontsize=12.5, color=INK, fontweight="bold")
    fig.savefig(out_png, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


ESTIMATOR_KEYS = {ProposedPF.name: "ours", BootstrapPF.name: "bootstrap", KalmanFilter.name: "kalman", RLS.name: "rls"}


def save_examples(example_runs, out_npz):
    """Store one seed per scenario (time series of mean/p05/p95 for every estimator) for the dashboard."""
    data = {}
    for i, (stream, results) in enumerate(example_runs):
        p = f"ex{i}_"
        data[p + "scenario"] = np.array(stream.scenario)
        data[p + "seed"] = np.array(stream.seed)
        data[p + "onset"] = np.array(stream.onset)
        data[p + "primary"] = np.array(stream.primary)
        data[p + "times"] = stream.times
        data[p + "truth"] = stream.true_health
        for name, (mean, lo, hi, _) in results.items():
            k = ESTIMATOR_KEYS[name]
            data[p + k + "_mean"], data[p + k + "_lo"], data[p + k + "_hi"] = mean, lo, hi
    data["n_examples"] = np.array(len(example_runs))
    np.savez_compressed(out_npz, **data)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join("results", "filter_comparison"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [42 + 7 * i for i in range(args.seeds)]

    rows, example_runs = [], []
    for label, yaml_name in SCENARIOS.items():
        for si, seed in enumerate(seeds):
            print(f"[record] {label} seed={seed}", flush=True)
            stream = record_stream(label, yaml_name, seed)
            results = {}
            for est_cls in ESTIMATORS:
                mean, lo, hi, ms = replay(stream, est_cls, seed=1000 + seed)
                results[est_cls.name] = (mean, lo, hi, ms)
                rows.append({"scenario": label, "seed": seed, "estimator": est_cls.name,
                             **metrics(stream, mean, lo, hi, ms)})
            if si == 0:
                example_runs.append((stream, results))

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "filter_metrics.csv"), index=False)
    keys = [k for k in df.columns if k not in ("scenario", "seed", "estimator")]
    agg = df.groupby("estimator")[keys].agg(["mean", "std"])
    agg.to_csv(os.path.join(args.out, "filter_summary.csv"))
    per_scen = df.groupby(["scenario", "estimator"])[keys].mean().round(3)
    per_scen.to_csv(os.path.join(args.out, "filter_per_scenario.csv"))

    summary = {n: {k: (agg.loc[n, (k, "mean")], agg.loc[n, (k, "std")]) for k in keys}
               for n in [e.name for e in ESTIMATORS]}
    plot(example_runs, summary, os.path.join(args.out, "filter_comparison.png"))
    save_examples(example_runs, os.path.join(args.out, "filter_examples.npz"))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n=== Overall (mean across scenarios x seeds) ===")
        print(df.groupby("estimator")[keys].mean().round(3))
        print("\n=== Per scenario ===")
        print(per_scen)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
