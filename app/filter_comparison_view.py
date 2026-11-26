"""Dashboard view: health-estimator comparison (proposed PF vs standard PF vs Kalman vs RLS).

Reads the stored output of ``python -m resident_auv.experiments.filter_comparison``
(results/filter_comparison/filter_metrics.csv and filter_examples.npz). Nothing is re-run here.
Ground-truth health in these plots is simulator truth, used only to score the estimators.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.analytics import CRITICAL, SERIES, TEXT, TEXT2, _layout

EST = [  # (key in npz, name in CSV, short label, colour) - fixed order, colour follows the estimator
    ("ours", "Proposed PF (ours)", "Ours (PF)", SERIES[0]),
    ("bootstrap", "Bootstrap PF (standard SIR)", "Standard PF", SERIES[1]),
    ("kalman", "Kalman filter (EKF/UKF)", "Kalman (EKF/UKF)", SERIES[2]),
    ("rls", "RLS (forgetting 0.98)", "RLS", SERIES[3]),
]
TRUTH = "#e2e8f0"


def results_dir(root: str) -> str:
    return os.path.join(root, "results", "filter_comparison")


def load_metrics(root: str) -> Optional[pd.DataFrame]:
    f = os.path.join(results_dir(root), "filter_metrics.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def load_examples(root: str) -> List[Dict[str, Any]]:
    f = os.path.join(results_dir(root), "filter_examples.npz")
    if not os.path.exists(f):
        return []
    z = np.load(f, allow_pickle=False)
    out = []
    for i in range(int(z["n_examples"])):
        p = f"ex{i}_"
        ex = {"scenario": str(z[p + "scenario"]), "seed": int(z[p + "seed"]), "onset": float(z[p + "onset"]),
              "primary": int(z[p + "primary"]), "times": z[p + "times"], "truth": z[p + "truth"]}
        for k, *_ in EST:
            ex[k] = (z[p + k + "_mean"], z[p + k + "_lo"], z[p + k + "_hi"])
        out.append(ex)
    return out


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over all scenarios x seeds, rows in fixed estimator order."""
    keys = ["rmse_all", "convergence_s", "false_alarm_pct", "lower_bound_coverage_pct",
            "invalid_bound_pct", "ms_per_update"]
    g = df.groupby("estimator")[keys]
    m, s = g.mean(), g.std()
    rows = []
    for _, name, short, _ in EST:
        r = {"Estimator": short}
        for k in keys:
            r[k] = m.loc[name, k]
            r[k + "_std"] = s.loc[name, k]
        rows.append(r)
    return pd.DataFrame(rows)


def display_table(sm: pd.DataFrame) -> pd.DataFrame:
    def pm(k, nd, unit=""):
        return [f"{a:.{nd}f} ± {b:.{nd}f}{unit}" for a, b in zip(sm[k], sm[k + "_std"])]
    return pd.DataFrame({
        "Estimator": sm["Estimator"],
        "RMSE (lower better)": pm("rmse_all", 3),
        "Time to lock onto fault (s)": pm("convergence_s", 1),
        "Healthy thruster flagged (%)": pm("false_alarm_pct", 1),
        "Lower bound covers truth (%)": pm("lower_bound_coverage_pct", 1),
        "Impossible bounds, outside [0,1] (%)": [f"{v:.1f}" for v in sm["invalid_bound_pct"]],
        "Compute per update (ms)": [f"{v:.2f}" for v in sm["ms_per_update"]],
    })


# ---------------------------------------------------------------------------------- figures
def fig_estimates(ex: Dict[str, Any], j: int) -> go.Figure:
    t = ex["times"]
    fig = go.Figure()
    for k, _, short, col in EST:
        fig.add_trace(go.Scatter(x=t, y=ex[k][0][:, j], name=short, mode="lines",
                                 line=dict(color=col, width=2), hovertemplate=f"{short} %{{y:.3f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=ex["truth"][:, j], name="True health (simulator)", mode="lines",
                             line=dict(color=TRUTH, width=2, dash="dash"), hovertemplate="truth %{y:.3f}<extra></extra>"))
    fig.add_vline(x=ex["onset"], line=dict(color=TEXT2, width=1, dash="dot"),
                  annotation_text="fault starts", annotation_font_color=TEXT2, annotation_position="bottom right")
    _layout(fig, f"Thruster T{j + 1} health estimate — all four filters track the fault about equally well",
            "time (s)", "health θ", height=400)
    fig.update_yaxes(range=[0, 1.1])
    return fig


def fig_bounds(ex: Dict[str, Any], j: int) -> go.Figure:
    t = ex["times"]
    fig = go.Figure()
    lo_k, hi_k = ex["kalman"][1][:, j], ex["kalman"][2][:, j]
    y_lo = max(min(float(np.min(lo_k)), float(np.min(ex["ours"][1][:, j]))) - 0.05, -0.6)
    y_hi = min(max(float(np.max(hi_k)), 1.0) + 0.08, 1.6)
    fig.add_hrect(y0=1.0, y1=1.6, fillcolor=CRITICAL, opacity=0.10, line_width=0)
    fig.add_hline(y=1.0, line=dict(color=CRITICAL, width=1.2),
                  annotation_text="impossible: health > 100 %", annotation_font_color=CRITICAL,
                  annotation_position="top right")
    if y_lo < 0.0:
        fig.add_hrect(y0=-0.6, y1=0.0, fillcolor=CRITICAL, opacity=0.10, line_width=0)
        fig.add_hline(y=0.0, line=dict(color=CRITICAL, width=1.2),
                      annotation_text="impossible: health < 0 %", annotation_font_color=CRITICAL,
                      annotation_position="bottom right")
    for k, label, col, alpha in (("kalman", "Kalman: mean ± 1.645σ", SERIES[2], 0.55),
                                 ("ours", "Ours: 5th–95th percentile", SERIES[0], 0.55)):
        _, lo, hi = ex[k]
        fig.add_trace(go.Scatter(x=t, y=hi[:, j], mode="lines", line=dict(width=0), showlegend=False,
                                 hovertemplate=f"{label.split(':')[0]} upper %{{y:.3f}}<extra></extra>"))
        rgba = f"rgba({int(col[1:3], 16)},{int(col[3:5], 16)},{int(col[5:7], 16)},{alpha})"
        fig.add_trace(go.Scatter(x=t, y=lo[:, j], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=rgba, name=label,
                                 hovertemplate=f"{label.split(':')[0]} lower %{{y:.3f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=ex["truth"][:, j], name="True health (simulator)", mode="lines",
                             line=dict(color=TRUTH, width=1.6, dash="dash"), hovertemplate="truth %{y:.3f}<extra></extra>"))
    pct = 100 * np.mean((lo_k < 0) | (hi_k > 1))
    _layout(fig, f"Thruster T{j + 1} uncertainty bounds — Kalman leaves the physical range {pct:.0f} % of the time, ours 0 %",
            "time (s)", "health θ", height=400)
    fig.update_yaxes(range=[y_lo, y_hi])
    return fig


def fig_bar(sm: pd.DataFrame, key: str, title: str, ytitle: str, fmt: str, show_err: bool = True) -> go.Figure:
    labels = [e[2] for e in EST]
    cols = [e[3] for e in EST]
    m = sm[key].to_numpy()
    s = np.nan_to_num(sm[key + "_std"].to_numpy())
    fig = go.Figure(go.Bar(
        x=labels, y=m, marker=dict(color=cols, line=dict(color="#0f1a26", width=2)),
        error_y=dict(type="data", array=s, color=TEXT2, thickness=1.2, width=4, visible=show_err),
        customdata=s, hovertemplate="%{x}<br>" + ("%{y:.3f} ± %{customdata:.3f}" if show_err else "%{y:.1f}") + "<extra></extra>",
    ))
    _layout(fig, title, "", ytitle, height=360)
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=58, r=16, t=64, b=40))
    top = float(np.max(m + (s if show_err else 0)))
    for lab, mi, si in zip(labels, m, s):  # value label sits above the error bar, never on it
        fig.add_annotation(x=lab, y=mi + (si if show_err else 0), text=fmt.format(mi), showarrow=False,
                           yshift=10, font=dict(color=TEXT, size=12))
    fig.update_yaxes(range=[0, top * 1.22 if top > 0 else 1])
    return fig


# ---------------------------------------------------------------------------------- render
def render(st, root: str) -> None:
    df = load_metrics(root)
    if df is None:
        st.info("No stored comparison yet. Run `python -m resident_auv.experiments.filter_comparison` "
                "(about 8 minutes) to generate it.")
        return
    sm = summary(df)
    n_runs = df.groupby("estimator").size().iloc[0]

    st.markdown(
        f"""<div class="tcard" style="min-height:0">
        <div class="hd">Why a particle filter for thruster health?</div>
        <div class="big">Same accuracy as Kalman / RLS — but the only estimator whose health bounds are always physically valid</div>
        <div class="ln"><span>Our planner builds d_safe and the return certificate on the <b style="display:inline">5th-percentile</b>
        health. A bound outside [0, 1] is unusable for that.</span></div>
        <div class="ln"><span>Impossible bounds: Ours <b class="ok" style="display:inline">{sm['invalid_bound_pct'][0]:.0f} %</b> ·
        Kalman <b class="bad" style="display:inline">{sm['invalid_bound_pct'][2]:.0f} %</b> ·
        RLS <b class="bad" style="display:inline">{sm['invalid_bound_pct'][3]:.0f} %</b> of the time</span></div>
        </div>""", unsafe_allow_html=True)
    st.caption(f"{n_runs} missions per estimator (S1–S5 × {df['seed'].nunique()} seeds). Each mission's recorded "
               "sensor stream is replayed through every estimator, so all four see identical data; "
               "simulator ground truth is used only for scoring. The model is linear in θ, so EKF and UKF reduce "
               "exactly to the Kalman filter shown.")

    cfg = {"displaylogo": False}
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(fig_bar(sm, "rmse_all", "Estimation error (RMSE) — a tie", "RMSE (lower is better)", "{:.3f}"),
                    width="stretch", config=cfg, key="fc_rmse")
    c2.plotly_chart(fig_bar(sm, "convergence_s", "Time to lock onto fault — PF ≈ Kalman", "seconds (lower is better)",
                            "{:.1f} s"), width="stretch", config=cfg, key="fc_conv")
    c3.plotly_chart(fig_bar(sm, "invalid_bound_pct", "Impossible bounds — only PFs stay in [0, 1]",
                            "% of time (lower is better)", "{:.0f} %", show_err=False),
                    width="stretch", config=cfg, key="fc_invalid")

    examples = load_examples(root)
    if examples:
        names = [f"{e['scenario']} · seed {e['seed']}" for e in examples]
        cs, ct = st.columns([3, 2])
        i = cs.selectbox("Example mission", range(len(examples)), format_func=lambda k: names[k], key="fc_ex")
        ex = examples[i]
        j = ct.selectbox("Thruster", range(4), index=ex["primary"], key=f"fc_thr_{i}",
                         format_func=lambda k: f"T{k + 1}" + ("  (faulty)" if k == ex["primary"] else ""))
        d1, d2 = st.columns(2)
        d1.plotly_chart(fig_estimates(ex, j), width="stretch", config=cfg, key="fc_est")
        d2.plotly_chart(fig_bounds(ex, j), width="stretch", config=cfg, key="fc_bounds")
    else:
        st.info("Time-series examples missing — re-run the comparison script to create filter_examples.npz.")

    with st.expander("Full metrics table and honest caveats", expanded=False):
        st.dataframe(display_table(sm), hide_index=True, width="stretch")
        st.markdown(
            "- The **standard particle filter performs the same as ours** — the advantage comes from using a particle "
            "filter, not from our two tweaks (excitation gating, likelihood clamp).\n"
            "- Kalman and RLS are slightly cheaper to compute, but all four are well under 1 ms per update.\n"
            "- Only these four estimators were compared; constrained / truncated Kalman variants were not tested.\n"
            "- All four settle *below* the true health after a fault (S1: about 0.31 vs 0.50). The data are consistent "
            "(batch least squares with the true current recovers the truth); the bias comes from the current "
            "estimator and health filter sharing the same residual, plus the θ ≤ 1 bound. It errs on the safe side. "
            "See *Known limitations* in the README.")
        png = os.path.join(results_dir(root), "filter_comparison.png")
        if os.path.exists(png):
            with open(png, "rb") as fh:
                st.download_button("Download static figure (PNG, for the report)", data=fh,
                                   file_name="filter_comparison.png", mime="image/png")
