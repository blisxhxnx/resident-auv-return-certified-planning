"""Resident AUV - Graph-Based Live Simulation dashboard.

Layout
------
* Main: the interactive 3D simulation (lattice graph, A*/LPA*, click-to-place obstacles,
  realistic AUV). It is served by an in-process engine + HTTP service (app/live_server.py)
  and embedded here; all simulation controls live in its toolbar.
* Below it: compact Engineering Telemetry (auto-refreshing) with secondary diagnostics
  in an expander.
* Sidebar: mission setup, live fault injection (actuator / battery / sensor), and the
  ENGINEERING ANALYTICS toggle that reveals the four analysis plots, plus
  the health-estimator comparison (PF vs Kalman vs RLS) from stored results.
"""

from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_vendor = os.path.join(_root, "vendor")
if _vendor not in sys.path:
    sys.path.insert(0, _vendor)
if _root not in sys.path:
    sys.path.insert(0, _root)

from app.analytics import all_figures, tracking_rmse  # noqa: E402
from app import filter_comparison_view as filter_view  # noqa: E402
from app.live_server import get_service  # noqa: E402
from resident_auv.experiments.run_batch import compute_summary_table  # noqa: E402
from resident_auv.live.engine import SCENARIOS, THRUSTER_NAMES  # noqa: E402

st.set_page_config(page_title="Resident AUV - Live Graph Simulation", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background:#070e17; color:#e2e8f0; }
.block-container { padding-top:1.4rem; padding-bottom:2rem; max-width:1600px; }
h1 { font-size:1.55rem !important; margin-bottom:0.1rem !important; }
.tcard { background:#0f1a26; border:1px solid #1e2d3d; border-radius:10px; padding:12px 14px; height:100%;
         min-height:132px; }
.tcard .hd { font-size:11px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#94a3b8;
             margin-bottom:6px; }
.tcard .big { font-size:21px; font-weight:700; line-height:1.15; margin-bottom:6px; color:#e2e8f0;
              font-variant-numeric:tabular-nums; }
.tcard .ln { display:flex; justify-content:space-between; gap:10px; font-size:12.5px; color:#94a3b8;
             padding:1px 0; }
.tcard .ln b { color:#e2e8f0; font-weight:600; font-variant-numeric:tabular-nums; text-align:right; }
.ok { color:#6ee7b7 !important; } .warn { color:#fcd34d !important; } .bad { color:#fda4af !important; }
.sec { font-size:13px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#94a3b8;
       margin:18px 0 8px 0; border-bottom:1px solid #1e2d3d; padding-bottom:4px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Starting live simulation engine ...")
def _service():
    return get_service()


svc = _service()
eng = svc.engine

# =============================================================================== SIDEBAR
st.sidebar.title("Mission Control")
st.sidebar.caption("Live controls apply immediately. Mission setup applies on *Apply & reset*.")

with st.sidebar.expander("1 · Mission setup", expanded=False):
    scn_keys = list(SCENARIOS.keys())
    scenario = st.selectbox("Scenario", scn_keys, index=scn_keys.index(eng.scenario),
                            format_func=lambda k: SCENARIOS[k]["label"])
    method_labels = {
        "proposed": "Proposed (adaptive margin + return certificate)",
        "b4_fixed_margin": "B4 - fixed safety margin",
        "b6_no_certificate": "B6 - return certificate disabled",
        "b2_unaware_energy": "B2 - health-unaware energy",
        "conventional": "Conventional baseline",
    }
    mkeys = list(method_labels.keys())
    method = st.selectbox("Planning method", mkeys, index=mkeys.index(eng.method) if eng.method in mkeys else 0,
                          format_func=lambda k: method_labels[k])
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=int(eng.seed), step=1)
    use_env = st.checkbox("Override scenario current / battery", value=False)
    cvx = st.slider("Current Vx (m/s)", -0.5, 0.5, 0.20, 0.05, disabled=not use_env)
    cvy = st.slider("Current Vy (m/s)", -0.5, 0.5, 0.15, 0.05, disabled=not use_env)
    cap = st.slider("Battery capacity (Wh)", 25.0, 120.0, 50.0, 5.0, disabled=not use_env)
    resv = st.slider("Mandatory reserve (%)", 10, 35, 20, 5, disabled=not use_env)
    if st.button("Apply & reset", type="primary", width="stretch"):
        env = {"current_vx": cvx, "current_vy": cvy, "capacity_wh": cap, "reserve_fraction": resv / 100.0} if use_env else {}
        eng.configure(scenario, method, int(seed), env)
        st.toast("Mission reset with new setup")

st.sidebar.markdown("**2 · Actuator fault**")
sched = st.sidebar.toggle("Scenario-scheduled fault (YAML)", value=True,
                          help=f"{eng.scheduled_fault['type']} fault on {THRUSTER_NAMES[eng.scheduled_fault['thruster']]}"
                               f" at t = {eng.scheduled_fault['time']:.0f} s")
manual = st.sidebar.toggle("Inject actuator fault now", value=False)
thr = st.sidebar.selectbox("Faulty thruster", [0, 1, 2, 3], index=2, format_func=lambda i: THRUSTER_NAMES[i])
sev_pct = st.sidebar.slider("Remaining effectiveness (%)", 0, 100, 50, 5)
profile = st.sidebar.selectbox("Fault profile", ["abrupt", "gradual"], index=0)

st.sidebar.markdown("**3 · Battery degradation**")
bat_on = st.sidebar.toggle("Degrade battery", value=False)
bat_loss = st.sidebar.slider("Stored charge lost (%)", 5, 60, 30, 5)
bat_mult = st.sidebar.slider("Consumption increase (%)", 0, 150, 60, 10)

st.sidebar.markdown("**4 · Sensor fault**")
sens_on = st.sidebar.toggle("Degrade sensor", value=False)
sens_type = st.sidebar.selectbox("Sensor", ["sonar", "nav"], index=0,
                                 format_func=lambda s: "Forward-looking sonar" if s == "sonar" else "DVL / IMU navigation")
sens_sev = st.sidebar.slider("Sensor fault severity (%)", 10, 100, 70, 10)

eng.apply_live_settings({
    "actuator": {"scheduled": sched, "manual": manual, "thruster": int(thr), "severity": sev_pct / 100.0,
                 "profile": profile},
    "battery": {"enabled": bat_on, "charge_loss": bat_loss / 100.0, "loss_multiplier": 1.0 + bat_mult / 100.0},
    "sensor": {"enabled": sens_on, "type": sens_type, "severity": sens_sev / 100.0},
})

st.sidebar.markdown("---")
show_analytics = st.sidebar.toggle("ENGINEERING ANALYTICS", value=False,
                                   help="Show the four engineering plots below the simulation")
show_truth = st.sidebar.toggle("Overlay simulator ground truth in plots", value=True,
                               help="True health is logged for evaluation only - never used by the planner")
show_bench = st.sidebar.toggle("Benchmark archive (S1-S5, 130 runs)", value=False)
show_filters = st.sidebar.toggle("Health-estimator comparison (PF vs Kalman vs RLS)", value=False,
                                 help="Stored results of resident_auv/experiments/filter_comparison.py")

# =============================================================================== MAIN
st.title("Resident AUV — Graph-Based Live Simulation")
st.caption("Health-belief-conditioned, return-certified navigation · A* initial planning · LPA* incremental "
           "replanning · click an edge to close it (LPA* replans) · **+ Add** places an area obstacle")

st.iframe(svc.url, height=820)


def _cls(ok):
    return "ok" if ok else "bad"


def _v(x, nd=2, unit=""):
    return "–" if x is None else f"{x:.{nd}f}{(' ' + unit) if unit else ''}"


def _card(title, big, lines, big_cls=""):
    rows = "".join(f'<div class="ln"><span>{k}</span><b class="{c}">{v}</b></div>' for k, v, c in lines)
    return f'<div class="tcard"><div class="hd">{title}</div><div class="big {big_cls}">{big}</div>{rows}</div>'


@st.fragment(run_every=1.5)
def telemetry():
    s = eng.snapshot()
    st.markdown('<div class="sec">Engineering telemetry</div>', unsafe_allow_html=True)
    c = s["cert"] or {}
    b, h, p = s["battery"], s["health"], s["plan"] or {}
    fa = s["faults"]["actuator"]
    worst = min(range(4), key=lambda i: h["mean"][i] or 1.0)
    status = s["finished"] or ("RUNNING" if s["running"] else "PAUSED")
    cols = st.columns(4)
    cols[0].markdown(_card("Mission", f"{s['mode']}", [
        ("Status", status, "ok" if s["finished"] == "DOCKED" else ""),
        ("Sim time", _v(s["t"], 1, "s"), ""),
        ("Current leg", s["leg"]["label"] or "–", ""),
        ("Speed over ground", _v(s["auv"]["speed"], 2, "m/s"), "")]), unsafe_allow_html=True)
    if c.get("enabled"):
        cert_big, cert_cls = ("CERTIFIED" if c["valid"] else "NOT CERTIFIED"), _cls(c["valid"])
    else:
        cert_big, cert_cls = "DISABLED", ""
    cols[1].markdown(_card("Return certificate", cert_big, [
        ("Energy margin", _v(c.get("margin_wh"), 2, "Wh"), _cls((c.get("margin_wh") or 0) > 0)),
        ("Predicted return energy", _v(c.get("return_wh"), 2, "Wh"), ""),
        ("Clearance on return route", _v(c.get("min_clearance"), 2, "m"), ""),
        ("Return ETA", _v(c.get("eta_s"), 0, "s"), "")], cert_cls), unsafe_allow_html=True)
    me = s["mission_energy"]
    cols[2].markdown(_card("Battery", f"{(b['soc'] or 0) * 100:.1f} %", [
        ("Remaining / reserve", f"{_v(b['remaining_wh'], 1)} / {_v(b['reserve_wh'], 1)} Wh", ""),
        ("Power draw", _v(b["power_w"], 0, "W"), ""),
        ("Mission + return need", _v(me.get("required_wh"), 2, "Wh"), ""),
        ("Mission feasible", "–" if me.get("feasible") is None else ("YES" if me["feasible"] else "NO"),
         _cls(me.get("feasible", True)))], "warn" if b["degraded"] else ""), unsafe_allow_html=True)
    cols[3].markdown(_card("Actuator health (belief)", f"T{worst + 1}: {(h['mean'][worst] or 0) * 100:.0f} %", [
        ("5th percentile (planning)", _v(h["p05"][worst], 2), ""),
        ("Belief uncertainty σ", _v(h["sigma"], 3), ""),
        ("Injected fault", (f"T{fa['thruster'] + 1} → {fa['severity'] * 100:.0f} %" if fa["active"] else
                            ("scheduled" if fa["pending"] else "none")), "bad" if fa["active"] else ""),
        ("Detected by PF", "YES" if fa["detected"] else "no", "warn" if fa["detected"] else "")],
        "warn" if (h["mean"][worst] or 1) < h["threshold"] else ""), unsafe_allow_html=True)

    hist = eng.history_copy()
    rmse = tracking_rmse(hist)
    cols = st.columns(4)
    cols[0].markdown(_card("Obstacle safety", _v(s["clearance"], 2, "m"), [
        ("Minimum clearance so far", _v(s["min_clearance"], 2, "m"), _cls((s["min_clearance"] or 1) > 0)),
        ("Adaptive d_safe", _v(s["d_safe"], 2, "m"), ""),
        ("Graph inflation radius", _v(s["graph_clearance"], 2, "m"), ""),
        ("Collision", "YES" if s["collision"] else "none", _cls(not s["collision"]))]), unsafe_allow_html=True)
    cols[1].markdown(_card("Graph planner", f"{p.get('algorithm', '–')}", [
        ("Vertices expanded", f"{p.get('expanded', '–')}" + (f" (A*: {p['ref_expanded']})" if p.get("ref_expanded") is not None else ""), ""),
        ("Planning time", _v(p.get("runtime_ms"), 2, "ms"), ""),
        ("Route energy cost", _v(s["route"]["cost_wh"], 2, "Wh"), ""),
        ("Plans: A* / LPA*", f"{s['plan_counts']['astar']} / {s['plan_counts']['lpa']}", "")]), unsafe_allow_html=True)
    cols[2].markdown(_card("Position tracking", _v(s["cross_track"], 2, "m"), [
        ("Cross-track RMSE", _v(rmse, 3, "m"), ""),
        ("Navigation error (now)", _v(hist["nav_err"][-1] if hist["nav_err"] else None, 3, "m"), ""),
        ("Leg target", "–" if not s["leg"]["target"] else f"({s['leg']['target'][0]:.0f}, {s['leg']['target'][1]:.0f}) m", ""),
        ("Placed obstacles", str(len(s["obstacles"]["user"])), "")]), unsafe_allow_html=True)
    sens = s["faults"]["sensor"]
    cols[3].markdown(_card("Sensors", "DEGRADED" if (sens["sonar"] or sens["nav"]) else "NOMINAL", [
        ("Sonar range", _v(s["sensors"]["sonar_range"], 1, "m"), "warn" if sens["sonar"] else ""),
        ("DVL / IMU noise", f"x{s['sensors']['nav_noise_factor']:.1f}", "warn" if sens["nav"] else ""),
        ("Battery degradation", "ACTIVE" if b["degraded"] else "off", "warn" if b["degraded"] else ""),
        ("Lost charge", _v(b["lost_wh"], 1, "Wh"), "")], "warn" if (sens["sonar"] or sens["nav"]) else "ok"),
        unsafe_allow_html=True)

    with st.expander("Secondary diagnostics", expanded=False):
        lim = s["limits"] or {}
        rows = [
            ("Vehicle pose (x, y, ψ)", f"{_v(s['auv']['x'])} m, {_v(s['auv']['y'])} m, {_v(s['auv']['psi'], 3)} rad"),
            ("Body velocity (u, v, r)", f"{_v(s['auv']['u'])} m/s, {_v(s['auv']['v'])} m/s, {_v(s['auv']['r'], 3)} rad/s"),
            ("Belief mean T1..T4", ", ".join(_v(v) for v in h["mean"])),
            ("Belief 5th pct T1..T4", ", ".join(_v(v) for v in h["p05"])),
            ("Thruster command T1..T4 (N)", ", ".join(_v(v, 1) for v in s["thrusters"]["cmd"])),
            ("Evasion acceleration a_evade", _v(lim.get("a_evade"), 3, "m/s²")),
            ("Sustainable cruise speed", _v(lim.get("v_cruise"), 2, "m/s")),
            ("Certificate reason", str(c.get("reason", "–"))),
            ("Certificate search min clearance (raw)", _v(c.get("search_min_clearance"), 2, "m")),
            ("Certificate slack threshold", _v(c.get("slack_wh"), 3, "Wh")),
            ("Last plan trigger", str(p.get("reason", "–"))),
            ("Affected vertices / changed edges", f"{p.get('affected', '–')} / {p.get('changed_edges', '–')}"),
            ("Blocked vertices", str(len(s["blocked_nodes"]))),
            ("Real-time factor", _v(s["realtime_factor"], 2, "×")),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Quantity", "Value"]), hide_index=True, width="stretch")
        ev = pd.DataFrame(eng.history_copy()["events"][::-1])
        if not ev.empty:
            st.markdown("**Event log**")
            st.dataframe(ev.rename(columns={"t": "t (s)", "kind": "type", "msg": "event"}), hide_index=True,
                         width="stretch", height=240)


telemetry()

if show_analytics:
    @st.fragment(run_every=3.0)
    def analytics():
        st.markdown('<div class="sec">Engineering analytics</div>', unsafe_allow_html=True)
        figs = all_figures(eng.history_copy(), show_truth=show_truth)
        cfg = {"displaylogo": False}
        st.plotly_chart(figs[0], width="stretch", config=cfg, key="an_traj")
        c1, c2 = st.columns(2)
        c1.plotly_chart(figs[1], width="stretch", config=cfg, key="an_energy")
        c2.plotly_chart(figs[2], width="stretch", config=cfg, key="an_clear")
        st.plotly_chart(figs[3], width="stretch", config=cfg, key="an_health")
    analytics()

if show_bench:
    st.markdown('<div class="sec">Benchmark archive (stored results, not re-run)</div>', unsafe_allow_html=True)
    csv_file = os.path.join(_root, "results", "batch_experiment_results.csv")
    comp_csv = os.path.join(_root, "results", "statistical_comparisons.csv")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        st.caption(f"{len(df)} runs · scenarios S1–S5 · seeds {df['seed'].min()}–{df['seed'].max()} · "
                   "reproduce with `python run.py --batch --seeds 5`")
        st.dataframe(compute_summary_table(df), width="stretch")
        if os.path.exists(comp_csv):
            st.markdown("**Paired hypothesis tests (vs proposed)**")
            st.dataframe(pd.read_csv(comp_csv), width="stretch")
        with open(csv_file, "rb") as fh:
            st.download_button("Download batch results CSV", data=fh, file_name="batch_experiment_results.csv",
                               mime="text/csv")
    else:
        st.info("Run `python run.py --batch --seeds 5` to generate the benchmark CSVs.")

if show_filters:
    st.markdown('<div class="sec">Health-estimator comparison (stored results, not re-run)</div>',
                unsafe_allow_html=True)
    filter_view.render(st, _root)
