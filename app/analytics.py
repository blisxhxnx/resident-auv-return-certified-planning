"""Engineering analytics for the live simulation: exactly four figures + telemetry helpers.

Every trace comes from ``LiveMissionEngine.history_copy()`` (recorded each 0.1 s step);
nothing here is synthesised. Ground-truth series (true health, true position) are
simulator values logged for evaluation only and are labelled as such.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go

# Dark-mode categorical steps (validated: lightness band, chroma, CVD/normal separation, contrast)
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500"]
TEXT, TEXT2, GRID, SURFACE = "#e2e8f0", "#94a3b8", "#1e2d3d", "#0f1a26"
ASTAR, LPA, ACTUAL = "#22d3ee", "#d17cf5", "#e2e8f0"
CRITICAL = "#e66767"
MAX_POINTS = 1500


def _layout(fig: go.Figure, title: str, xt: str, yt: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(family="Segoe UI, Roboto, sans-serif", size=12, color=TEXT2),
        margin=dict(l=58, r=16, t=44, b=92),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0.0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=TEXT)),
        hovermode="x unified", hoverlabel=dict(bgcolor="#0b1520", font=dict(color=TEXT)),
    )
    ax = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#2b3b4d", tickfont=dict(color=TEXT2),
              title_font=dict(color=TEXT2, size=12))
    fig.update_xaxes(title_text=xt, **ax)
    fig.update_yaxes(title_text=yt, **ax)
    return fig


def _idx(n: int) -> np.ndarray:
    if n <= MAX_POINTS:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, MAX_POINTS).astype(int))


def _col(h: Dict[str, list], key: str, ix: np.ndarray) -> List[Any]:
    v = h[key]
    return [v[i] for i in ix]


def _empty(fig: go.Figure) -> go.Figure:
    fig.add_annotation(text="No telemetry yet - press Start in the simulation view", showarrow=False,
                       font=dict(color=TEXT2, size=13), xref="paper", yref="paper", x=0.5, y=0.5)
    return fig


# ---------------------------------------------------------------- 1. trajectory
def fig_trajectory(h: Dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    for k, (sx, sy, sr, st) in enumerate(h["structures"]):
        fig.add_shape(type="circle", x0=sx - sr, x1=sx + sr, y0=sy - sr, y1=sy + sr,
                      line=dict(color="#8d96a3"), fillcolor="rgba(141,150,163,0.25)")
    for o in h["user_obstacles"]:
        fig.add_shape(type="circle", x0=o["x"] - o["r"], x1=o["x"] + o["r"], y0=o["y"] - o["r"], y1=o["y"] + o["r"],
                      line=dict(color="#f97316"), fillcolor="rgba(249,115,22,0.30)")
    shown = set()
    routes = [r for r in h["routes"] if "energy cost" not in r.get("reason", "")][-10:]
    for r in routes:
        pts = [p for p in r["points"] if p[0] is not None]
        if len(pts) < 2:
            continue
        lpa = r["algorithm"] == "LPA*"
        name = "Planned route - LPA* replan" if lpa else "Planned route - A* (initial, per leg)"
        fig.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", name=name, legendgroup=name,
            showlegend=name not in shown, line=dict(color=LPA if lpa else ASTAR, width=2, dash="dash"),
            hovertemplate=f"{r['algorithm']} @ t={r['t']:.1f} s ({r['leg']})<br>x %{{x:.1f}} m, y %{{y:.1f}} m<extra></extra>"))
        shown.add(name)
    n = len(h["t"])
    if n:
        ix = _idx(n)
        fig.add_trace(go.Scatter(x=_col(h, "x", ix), y=_col(h, "y", ix), mode="lines", name="Actual trajectory",
                                 line=dict(color=ACTUAL, width=2.5), customdata=_col(h, "t", ix),
                                 hovertemplate="t %{customdata:.1f} s<br>x %{x:.2f} m, y %{y:.2f} m<extra></extra>"))
    wps = h["waypoints"]
    fig.add_trace(go.Scatter(x=[w[0] for w in wps], y=[w[1] for w in wps], mode="markers+text", name="Inspection waypoints",
                             text=[f"WP{i + 1}" for i in range(len(wps))], textposition="top center",
                             textfont=dict(color=TEXT), marker=dict(symbol="diamond", size=11, color="#e0f2fe")))
    fig.add_trace(go.Scatter(x=[h["dock"][0]], y=[h["dock"][1]], mode="markers+text", name="Dock", text=["Dock"],
                             textposition="bottom center", textfont=dict(color=TEXT),
                             marker=dict(symbol="square", size=13, color="#34d399")))
    _layout(fig, "1 · Planned vs actual AUV trajectory", "x (m)", "y (m)", height=440)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig if (n or h["routes"]) else _empty(fig)


def _cert_invalid_spans(t: List[float], valid: List[bool]):
    spans, start = [], None
    for ti, v in zip(t, valid):
        if not v and start is None:
            start = ti
        elif v and start is not None:
            spans.append((start, ti))
            start = None
    if start is not None and t:
        spans.append((start, t[-1]))
    return spans


# ---------------------------------------------------------------- 2. energy
def fig_energy(h: Dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    n = len(h["t"])
    if not n:
        return _empty(_layout(fig, "2 · Battery energy and predicted return requirement", "Time (s)", "Energy (Wh)"))
    ix = _idx(n)
    t = _col(h, "t", ix)
    rem = _col(h, "remaining_wh", ix)
    res = _col(h, "reserve_wh", ix)
    ret = _col(h, "return_wh", ix)
    req = [None if r is None else rs + r for rs, r in zip(res, ret)]
    for a, b in _cert_invalid_spans(_col(h, "t", ix), _col(h, "cert_valid", ix)):
        fig.add_vrect(x0=a, x1=b, fillcolor="rgba(230,103,103,0.12)", line_width=0)
    fig.add_trace(go.Scatter(x=t, y=rem, name="Remaining battery energy", line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{y:.2f} Wh"))
    fig.add_trace(go.Scatter(x=t, y=req, name="Required: reserve + predicted return", line=dict(color=SERIES[1], width=2),
                             hovertemplate="%{y:.2f} Wh"))
    fig.add_trace(go.Scatter(x=t, y=res, name="Mandatory reserve", line=dict(color=TEXT2, width=1.5, dash="dot"),
                             hovertemplate="%{y:.2f} Wh"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Return certificate not valid (shaded)",
                             marker=dict(symbol="square", size=12, color="rgba(230,103,103,0.35)"), hoverinfo="skip"))
    return _layout(fig, "2 · Battery energy and predicted return requirement", "Time (s)", "Energy (Wh)")


# ---------------------------------------------------------------- 3. clearance
def fig_clearance(h: Dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    n = len(h["t"])
    if not n:
        return _empty(_layout(fig, "3 · Obstacle clearance and safety distance", "Time (s)", "Surface clearance (m)"))
    ix = _idx(n)
    t = _col(h, "t", ix)
    clr = _col(h, "clearance", ix)
    buf = _col(h, "buffer", ix)
    fig.add_trace(go.Scatter(x=t, y=clr, name="Clearance to nearest obstacle", line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{y:.2f} m", connectgaps=False))
    fig.add_trace(go.Scatter(x=t, y=buf, name="Required safety buffer (d_safe − r_AUV − r_obs)",
                             line=dict(color=SERIES[1], width=2, dash="dash"), hovertemplate="%{y:.2f} m"))
    fig.add_hline(y=0.0, line=dict(color=CRITICAL, width=1.5),
                  annotation_text="contact (0 m)", annotation_font_color=CRITICAL, annotation_position="top right")
    _layout(fig, "3 · Obstacle clearance and safety distance", "Time (s)", "Surface clearance (m)")
    finite = [c for c in clr if c is not None]
    top = max(6.0, min(25.0, (max(finite) if finite else 6.0) * 1.05))
    fig.update_yaxes(range=[-0.5, top])
    return fig


# ---------------------------------------------------------------- 4. health
def fig_health(h: Dict[str, Any], show_truth: bool = True) -> go.Figure:
    fig = go.Figure()
    n = len(h["t"])
    if not n:
        return _empty(_layout(fig, "4 · Thruster health belief and fault monitoring", "Time (s)", "Effectiveness θ (–)"))
    ix = _idx(n)
    t = _col(h, "t", ix)
    mean = np.array(_col(h, "mean", ix))
    p05 = np.array(_col(h, "p05", ix))
    true = np.array(_col(h, "true", ix))
    for i in range(4):
        g = f"T{i + 1}"
        fig.add_trace(go.Scatter(x=t, y=mean[:, i], name=f"T{i + 1} belief mean", legendgroup=g,
                                 line=dict(color=SERIES[i], width=2), hovertemplate=f"T{i + 1} mean %{{y:.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=t, y=p05[:, i], name=f"T{i + 1} 5th pct", legendgroup=g, showlegend=False,
                                 line=dict(color=SERIES[i], width=1, dash="dot"),
                                 hovertemplate=f"T{i + 1} 5th pct %{{y:.2f}}<extra></extra>"))
        if show_truth:
            fig.add_trace(go.Scatter(x=t, y=true[:, i], name=f"T{i + 1} simulator truth", legendgroup=g, showlegend=False,
                                     line=dict(color=SERIES[i], width=1.2, dash="dash"), opacity=0.55,
                                     hovertemplate=f"T{i + 1} truth %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=0.75, line=dict(color=TEXT2, width=1, dash="dot"),
                  annotation_text="detection threshold 0.75", annotation_font_color=TEXT2, annotation_position="bottom left")
    if h.get("fault_onset") is not None:
        fig.add_vline(x=h["fault_onset"], line=dict(color=CRITICAL, width=1.5),
                      annotation_text=f"fault onset (T{(h.get('fault_thruster') or 0) + 1})",
                      annotation_font_color=CRITICAL, annotation_position="top left")
    _layout(fig, "4 · Thruster health belief and fault monitoring", "Time (s)", "Effectiveness θ (–)", height=400)
    fig.update_yaxes(range=[0, 1.05])
    fig.update_layout(margin=dict(b=110))
    fig.add_annotation(text="solid: belief mean · dotted: 5th percentile (used for planning)"
                            + (" · dashed: simulator truth (evaluation only)" if show_truth else ""),
                       xref="paper", yref="paper", x=0.0, y=-0.36, showarrow=False,
                       font=dict(size=10.5, color=TEXT2), xanchor="left")
    return fig


def all_figures(h: Dict[str, Any], show_truth: bool = True) -> List[go.Figure]:
    return [fig_trajectory(h), fig_energy(h), fig_clearance(h), fig_health(h, show_truth)]


def tracking_rmse(h: Dict[str, Any]) -> Optional[float]:
    vals = [c for c in h["cross_track"] if c is not None]
    return math.sqrt(sum(c * c for c in vals) / len(vals)) if vals else None
