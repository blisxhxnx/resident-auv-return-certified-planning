"""Realistic 60 FPS interactive subsea live simulation canvas component for Streamlit."""

from __future__ import annotations
import json
import math
from resident_auv.experiments.run_scenario import SimulationLog


def build_live_simulation_html(log: SimulationLog, height: int = 700) -> str:
    """Generate self-contained HTML5 Canvas + WebGL-style 60 FPS subsea animation engine."""
    
    # Extract trajectory telemetry data
    n_steps = len(log.times)
    total_time = log.times[-1] if n_steps > 0 else 80.0
    
    # Coordinates of key graph vertices
    dock_x = float(getattr(log.config, "dock_x", 0.0))
    dock_y = float(getattr(log.config, "dock_y", 0.0))
    init_x = float(getattr(log.config, "init_x", log.auv_x[0] if len(log.auv_x) > 0 else 2.0))
    init_y = float(getattr(log.config, "init_y", log.auv_y[0] if len(log.auv_y) > 0 else 2.0))
    waypoints = [[round(float(w[0]), 1), round(float(w[1]), 1)] for w in getattr(log.config, "waypoints", [])]
    
    # Build compact frame list
    frames = []
    if n_steps == 0:
        frames.append({
            "t": 0.0, "x": init_x, "y": init_y, "psi": 0.0,
            "u": 0.0, "v": 0.0, "r": 0.0, "soc": 1.0,
            "margin": 20.0, "valid": True, "clear": 5.0,
            "d_safe": 2.3, "mode": "MISSION",
            "th_true": [1, 1, 1, 1], "th_est": [1, 1, 1, 1],
            "p05": [0.9, 0.9, 0.9, 0.9], "p95": [1, 1, 1, 1],
            "cur": [0.2, 0.15], "obs": {}
        })
    else:
        for i in range(n_steps):
            obs_dict = {}
            if hasattr(log, "obstacles_positions") and i < len(log.obstacles_positions):
                obs_dict = {
                    str(k): [round(float(v[0]), 2), round(float(v[1]), 2)]
                    for k, v in log.obstacles_positions[i].items()
                }
            frames.append({
                "t": round(float(log.times[i]), 2),
                "x": round(float(log.auv_x[i]), 2),
                "y": round(float(log.auv_y[i]), 2),
                "psi": round(float(log.auv_psi[i]), 3),
                "u": round(float(log.auv_u[i]), 2),
                "v": round(float(log.auv_v[i]), 2),
                "r": round(float(log.auv_r[i]), 3),
                "soc": round(float(log.battery_soc[i]), 3) if i < len(log.battery_soc) else 1.0,
                "margin": round(float(log.cert_margin_wh[i]), 1) if i < len(log.cert_margin_wh) else 20.0,
                "valid": bool(log.cert_valid[i]) if i < len(log.cert_valid) else True,
                "clear": round(float(log.min_clearances[i]), 2) if i < len(log.min_clearances) else 5.0,
                "d_safe": round(float(log.d_safe_history[i]), 2) if i < len(log.d_safe_history) else 2.3,
                "mode": str(log.planner_modes[i]) if i < len(log.planner_modes) else "MISSION",
                "th_true": [round(float(v), 2) for v in log.true_health[i]] if i < len(log.true_health) else [1, 1, 1, 1],
                "th_est": [round(float(v), 2) for v in log.estimated_health[i]] if i < len(log.estimated_health) else [1, 1, 1, 1],
                "p05": [round(float(v), 2) for v in log.p05_health[i]] if i < len(log.p05_health) else [0.9, 0.9, 0.9, 0.9],
                "p95": [round(float(v), 2) for v in log.p95_health[i]] if i < len(log.p95_health) else [1, 1, 1, 1],
                "cur": [round(float(v), 2) for v in log.true_current[i]] if i < len(log.true_current) else [0.2, 0.15],
                "obs": obs_dict,
            })

    # Subsea structures as static hazard vertices
    structures = []
    for s in getattr(log.config, "structures", []):
        structures.append([round(float(s[0]), 2), round(float(s[1]), 2), round(float(s[2]), 2), str(s[3])])
    
    # Return path from certificate back to Goal Node
    return_path = []
    if log.cert_latest_return_path:
        return_path = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in log.cert_latest_return_path]
    elif len(waypoints) > 0:
        return_path = [[init_x, init_y], [dock_x, dock_y]]

    # Compute graph edges and Euclidean distances
    graph_edges = []
    if len(waypoints) > 0:
        d_s = math.hypot(waypoints[0][0] - init_x, waypoints[0][1] - init_y)
        graph_edges.append({
            "from": "S",
            "to": "N1",
            "p1": [init_x, init_y],
            "p2": waypoints[0],
            "dist": round(d_s, 1),
        })
    for idx in range(len(waypoints) - 1):
        d_e = math.hypot(waypoints[idx+1][0] - waypoints[idx][0], waypoints[idx+1][1] - waypoints[idx][1])
        graph_edges.append({
            "from": f"N{idx+1}",
            "to": f"N{idx+2}",
            "p1": waypoints[idx],
            "p2": waypoints[idx+1],
            "dist": round(d_e, 1),
        })

    scenario_name = log.scenario_name
    method_name = log.method_name

    json_payload = json.dumps({
        "scenario": scenario_name,
        "method": method_name,
        "total_time": total_time,
        "start_node": [init_x, init_y],
        "goal_node": [dock_x, dock_y],
        "dock": [dock_x, dock_y],
        "waypoints": waypoints,
        "edges": graph_edges,
        "structures": structures,
        "return_path": return_path,
        "frames": frames,
    })

    scrubber_max = max(0, len(frames) - 1)

    html_code = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; }}
    body {{ background: #060b13; color: #e2e8f0; overflow: hidden; }}
    #sim-container {{ position: relative; width: 100%; height: {height}px; background: #060b13; border-radius: 8px; border: 1px solid #1e293b; overflow: hidden; }}
    canvas {{ display: block; width: 100%; height: 100%; }}
    
    #error-overlay {{
        display: none;
        position: absolute;
        top: 10px;
        left: 10px;
        right: 10px;
        background: rgba(220, 38, 38, 0.92);
        color: white;
        padding: 12px 16px;
        border-radius: 6px;
        font-size: 13px;
        font-family: monospace;
        z-index: 9999;
    }}
    
    /* Top Horizontal Graph Status Bar */
    #top-bar {{
        position: absolute;
        top: 10px;
        left: 12px;
        right: 12px;
        height: 48px;
        background: rgba(15, 23, 42, 0.88);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 16px;
        z-index: 10;
        font-size: 12px;
    }}
    .bar-section {{ display: flex; align-items: center; gap: 10px; }}
    .badge {{
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 11px;
        font-family: monospace;
        letter-spacing: 0.5px;
    }}
    .badge-primary {{ background: #0284c7; color: white; }}
    .badge-success {{ background: #059669; color: white; }}
    .badge-warning {{ background: #d97706; color: white; }}
    .badge-danger {{ background: #dc2626; color: white; }}
    .badge-dark {{ background: #1e293b; color: #94a3b8; border: 1px solid #334155; }}

    /* On-canvas bottom control bar */
    #controls-bar {{
        position: absolute;
        bottom: 10px;
        left: 12px;
        right: 12px;
        height: 46px;
        background: rgba(15, 23, 42, 0.90);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 8px;
        display: flex;
        align-items: center;
        padding: 0 14px;
        gap: 12px;
        z-index: 10;
    }}
    .ctrl-btn {{
        background: #1e293b;
        color: #f8fafc;
        border: 1px solid #334155;
        padding: 6px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        display: flex;
        align-items: center;
        gap: 5px;
        transition: all 0.15s ease;
    }}
    .ctrl-btn:hover {{ background: #334155; border-color: #38bdf8; }}
    .ctrl-btn.active {{ background: #0284c7; border-color: #38bdf8; }}
    .ctrl-btn.primary {{ background: #0284c7; }}
    .ctrl-btn.primary:hover {{ background: #0369a1; }}
    
    #scrubber-container {{ flex: 1; display: flex; align-items: center; gap: 10px; }}
    #scrubber {{
        flex: 1;
        -webkit-appearance: none;
        height: 5px;
        background: #334155;
        border-radius: 3px;
        outline: none;
        cursor: pointer;
    }}
    #scrubber::-webkit-slider-thumb {{
        -webkit-appearance: none;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        background: #38bdf8;
        cursor: pointer;
        box-shadow: 0 0 6px rgba(56, 189, 248, 0.8);
    }}
    #timeDisplay {{ font-size: 12px; font-weight: 700; color: #94a3b8; min-width: 58px; font-family: monospace; }}
    .speed-btn-group {{ display: flex; gap: 4px; }}
    .speed-btn {{ padding: 4px 7px; font-size: 11px; font-weight: 700; border-radius: 4px; background: #1e293b; color: #94a3b8; border: 1px solid #334155; cursor: pointer; }}
    .speed-btn.active {{ background: #0284c7; color: white; border-color: #38bdf8; }}
</style>
</head>
<body>
<div id="sim-container">
    <div id="error-overlay"></div>

    <!-- Top Sleek Graph Cockpit Status Header -->
    <div id="top-bar">
        <div class="bar-section">
            <span style="font-weight: 700; color: #f8fafc;" id="topScenario">GRAPH: S1 INSPECTION</span>
            <span class="badge badge-primary" id="topMode">MODE: MISSION</span>
            <span class="badge badge-dark" id="topTime">T: 00.0s [1.0x]</span>
        </div>
        <div class="bar-section">
            <span style="color: #94a3b8; font-size: 11px; font-family: monospace;">GRAPH TOPOLOGY:</span>
            <span style="color: #10b981; font-weight: bold;">● START (S)</span>
            <span style="color: #64748b;">➔</span>
            <span style="color: #38bdf8; font-weight: bold;">◆ NODES (1, 2, 3)</span>
            <span style="color: #64748b;">➔</span>
            <span style="color: #f59e0b; font-weight: bold;">■ GOAL (DOCK)</span>
        </div>
        <div class="bar-section">
            <span class="badge badge-success" id="topMargin">RETURN: +23.7 Wh (CERTIFIED)</span>
            <span style="font-family: monospace; font-size: 11px; color: #cbd5e1;" id="topHealth">T1-4: 100% 100% 50% 100%</span>
        </div>
    </div>

    <canvas id="simCanvas"></canvas>
    
    <!-- Bottom Timeline and Controls -->
    <div id="controls-bar">
        <button id="btnPlay" class="ctrl-btn primary">⏸ Pause</button>
        <button id="btnReset" class="ctrl-btn">↺ Restart</button>
        
        <div class="speed-btn-group">
            <button class="speed-btn" data-speed="0.5">0.5x</button>
            <button class="speed-btn active" data-speed="1.0">1.0x</button>
            <button class="speed-btn" data-speed="2.0">2.0x</button>
            <button class="speed-btn" data-speed="4.0">4.0x</button>
        </div>

        <div id="scrubber-container">
            <input type="range" id="scrubber" min="0" max="{scrubber_max}" value="0" step="1">
            <span id="timeDisplay">00.0 s</span>
        </div>

        <button id="btnCam" class="ctrl-btn active">🌐 View: Full Graph</button>
    </div>
</div>

<script>
window.addEventListener('error', function(e) {{
    console.error("Simulation Canvas Error:", e.error || e.message);
    const errOverlay = document.getElementById('error-overlay');
    if (errOverlay) {{
        errOverlay.style.display = 'block';
        errOverlay.innerText = "Simulation Canvas Error: " + (e.error ? (e.error.stack || e.error.message) : e.message);
    }}
}});

const DATA = {json_payload};

const canvas = document.getElementById('simCanvas');
const ctx = canvas.getContext('2d');
const btnPlay = document.getElementById('btnPlay');
const btnReset = document.getElementById('btnReset');
const scrubber = document.getElementById('scrubber');
const timeDisplay = document.getElementById('timeDisplay');
const btnCam = document.getElementById('btnCam');
const speedBtns = document.querySelectorAll('.speed-btn');

const topScenario = document.getElementById('topScenario');
const topMode = document.getElementById('topMode');
const topTime = document.getElementById('topTime');
const topMargin = document.getElementById('topMargin');
const topHealth = document.getElementById('topHealth');

let isPlaying = true;
let simSpeed = 1.0;
let followCam = false; // False by default so the FULL GRAPH is stable, centered, and 100% visible!
let currentFrameIdx = 0.0;
let lastTimestamp = performance.now();

// Viewport Camera parameters
let camX = 18.0;
let camY = 4.0;
let scale = 18.0;

// Trajectory breadcrumbs
const trajectoryPoints = [];

// Helper function to draw rounded rectangles
function roundRect(context, x, y, w, h, r) {{
    if (context.roundRect) {{
        context.beginPath();
        context.roundRect(x, y, w, h, r);
    }} else {{
        context.beginPath();
        context.moveTo(x + r, y);
        context.lineTo(x + w - r, y);
        context.quadraticCurveTo(x + w, y, x + w, y + r);
        context.lineTo(x + w, y + h - r);
        context.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        context.lineTo(x + r, y + h);
        context.quadraticCurveTo(x, y + h, x, y + h - r);
        context.lineTo(x, y + r);
        context.quadraticCurveTo(x, y, x + r, y);
        context.closePath();
    }}
}}

// Helper function to draw clean high-contrast pill badges without text collisions
function drawPillBadge(text, x, y, bgColor, textColor, borderColor, fontSize) {{
    fontSize = fontSize || 10;
    ctx.font = 'bold ' + fontSize + 'px monospace';
    const textW = ctx.measureText(text).width;
    const padX = 6;
    const padY = 3;
    const badgeW = textW + padX * 2;
    const badgeH = fontSize + padY * 2;
    const rx = Math.round(x - badgeW / 2);
    const ry = Math.round(y - badgeH / 2);

    ctx.save();
    ctx.fillStyle = bgColor || 'rgba(15, 23, 42, 0.92)';
    roundRect(ctx, rx, ry, badgeW, badgeH, 4);
    ctx.fill();
    if (borderColor) {{
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1.0;
        ctx.stroke();
    }}
    ctx.fillStyle = textColor || '#f8fafc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y);
    ctx.restore();
}}

// Automatically fit the entire graph into the canvas viewport
function autoFitGraph() {{
    let minX = Math.min(DATA.start_node[0], DATA.goal_node[0]);
    let maxX = Math.max(DATA.start_node[0], DATA.goal_node[0]);
    let minY = Math.min(DATA.start_node[1], DATA.goal_node[1]);
    let maxY = Math.max(DATA.start_node[1], DATA.goal_node[1]);

    if (DATA.waypoints) {{
        DATA.waypoints.forEach(wp => {{
            minX = Math.min(minX, wp[0]);
            maxX = Math.max(maxX, wp[0]);
            minY = Math.min(minY, wp[1]);
            maxY = Math.max(maxY, wp[1]);
        }});
    }}

    // Add safe padding margin
    minX -= 5.0;
    maxX += 5.0;
    minY -= 6.0;
    maxY += 6.0;

    const spanX = Math.max(12.0, maxX - minX);
    const spanY = Math.max(8.0, maxY - minY);
    const dpr = window.devicePixelRatio || 1;
    const viewW = canvas.width / dpr;
    const viewH = canvas.height / dpr;

    const availW = Math.max(200, viewW - 40);
    const availH = Math.max(200, viewH - 120);

    const fitScale = Math.min(availW / spanX, availH / spanY, 26.0);
    
    if (!followCam) {{
        camX = (minX + maxX) / 2.0;
        camY = (minY + maxY) / 2.0;
        scale = fitScale;
    }}
}}

function resizeCanvas() {{
    const dpr = window.devicePixelRatio || 1;
    const container = document.getElementById('sim-container');
    let w = (container && container.clientWidth > 50) ? container.clientWidth : (window.innerWidth || 920);
    let h = (container && container.clientHeight > 50) ? container.clientHeight : (window.innerHeight || 680);
    if (!w || w < 200) w = 920;
    if (!h || h < 200) h = 680;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    autoFitGraph();
}}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();
setTimeout(resizeCanvas, 50);
setTimeout(resizeCanvas, 200);

function worldToScreen(wx, wy) {{
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.width / dpr;
    const h = canvas.height / dpr;
    const sx = w * 0.50 + (wx - camX) * scale;
    const sy = h * 0.52 - (wy - camY) * scale;
    return [sx, sy];
}}

// Controls
if (btnPlay) {{
    btnPlay.addEventListener('click', () => {{
        isPlaying = !isPlaying;
        btnPlay.innerText = isPlaying ? "⏸ Pause" : "▶ Play";
        btnPlay.classList.toggle('primary', isPlaying);
    }});
}}

if (btnReset) {{
    btnReset.addEventListener('click', () => {{
        currentFrameIdx = 0.0;
        trajectoryPoints.length = 0;
        if (scrubber) scrubber.value = 0;
        isPlaying = true;
        if (btnPlay) btnPlay.innerText = "⏸ Pause";
    }});
}}

if (btnCam) {{
    btnCam.addEventListener('click', () => {{
        followCam = !followCam;
        btnCam.innerText = followCam ? "🎥 View: Follow AUV" : "🌐 View: Full Graph";
        btnCam.classList.toggle('active', !followCam);
        if (!followCam) autoFitGraph();
    }});
}}

speedBtns.forEach(btn => {{
    btn.addEventListener('click', () => {{
        speedBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        simSpeed = parseFloat(btn.dataset.speed);
    }});
}});

if (scrubber) {{
    scrubber.addEventListener('input', () => {{
        currentFrameIdx = parseFloat(scrubber.value);
        const f = DATA.frames[Math.floor(currentFrameIdx)] || DATA.frames[0];
        if (timeDisplay && f) timeDisplay.innerText = f.t.toFixed(1) + " s";
    }});
}}

// Main Render Loop
function animate(now) {{
    requestAnimationFrame(animate);
    
    if (canvas.width <= 10 || canvas.height <= 10) {{
        resizeCanvas();
    }}

    if (!DATA.frames || DATA.frames.length === 0) {{
        return;
    }}

    const dt = Math.min(0.05, (now - lastTimestamp) / 1000.0);
    lastTimestamp = now;

    const maxIdx = DATA.frames.length - 1;
    if (isPlaying && maxIdx > 0) {{
        currentFrameIdx += (dt * 10.0 * simSpeed);
        if (currentFrameIdx >= maxIdx) {{
            currentFrameIdx = maxIdx;
            isPlaying = false;
            if (btnPlay) btnPlay.innerText = "▶ Replay";
        }}
        if (scrubber) scrubber.value = Math.floor(currentFrameIdx);
    }}

    const idxFloor = Math.floor(currentFrameIdx);
    const idxCeil = Math.min(maxIdx, idxFloor + 1);
    const alpha = currentFrameIdx - idxFloor;

    const f1 = DATA.frames[idxFloor] || DATA.frames[0];
    const f2 = DATA.frames[idxCeil] || f1;

    // Interpolate state
    const curState = {{
        t: f1.t + (f2.t - f1.t) * alpha,
        x: f1.x + (f2.x - f1.x) * alpha,
        y: f1.y + (f2.y - f1.y) * alpha,
        psi: f1.psi + (f2.psi - f1.psi) * alpha,
        u: f1.u,
        v: f1.v,
        r: f1.r,
        soc: f1.soc,
        margin: f1.margin,
        valid: f1.valid,
        clear: f1.clear,
        d_safe: f1.d_safe,
        mode: f1.mode,
        th_true: f1.th_true,
        th_est: f1.th_est,
        p05: f1.p05,
        p95: f1.p95,
        cur: f1.cur
    }};

    // Update trajectory points
    if (trajectoryPoints.length === 0 || Math.hypot(curState.x - trajectoryPoints[trajectoryPoints.length - 1][0], curState.y - trajectoryPoints[trajectoryPoints.length - 1][1]) > 0.4) {{
        trajectoryPoints.push([curState.x, curState.y]);
        if (trajectoryPoints.length > 500) trajectoryPoints.shift();
    }}

    // Interpolate moving dynamic obstacles
    const curObs = {{}};
    if (f1.obs) {{
        for (let [k, pos1] of Object.entries(f1.obs)) {{
            const pos2 = (f2.obs && f2.obs[k]) ? f2.obs[k] : pos1;
            curObs[k] = [
                pos1[0] + (pos2[0] - pos1[0]) * alpha,
                pos1[1] + (pos2[1] - pos1[1]) * alpha
            ];
        }}
    }}

    // Update Top Status Header elements
    if (timeDisplay) timeDisplay.innerText = curState.t.toFixed(1) + " s";
    if (topTime) topTime.innerText = `T: ${{curState.t.toFixed(1)}}s [${{simSpeed}}x]`;
    if (topMode) {{
        topMode.innerText = `MODE: ${{curState.mode}}`;
        topMode.className = "badge " + (curState.mode === 'AVOID' ? "badge-danger" : (curState.mode === 'RETURN' ? "badge-warning" : (curState.mode === 'DOCKED' ? "badge-success" : "badge-primary")));
    }}
    if (topMargin) {{
        const isCertValid = curState.valid && curState.margin > 0;
        topMargin.innerText = isCertValid ? `RETURN: +${{curState.margin.toFixed(1)}} Wh (CERTIFIED)` : `MARGIN RISK: ${{curState.margin.toFixed(1)}} Wh`;
        topMargin.className = "badge " + (isCertValid ? "badge-success" : "badge-danger");
    }}
    if (topHealth) {{
        topHealth.innerText = `T1-4: ${{(curState.th_est[0]*100).toFixed(0)}}% ${{(curState.th_est[1]*100).toFixed(0)}}% ${{(curState.th_est[2]*100).toFixed(0)}}% ${{(curState.th_est[3]*100).toFixed(0)}}%`;
    }}

    // Camera follow behavior
    if (followCam) {{
        camX += (curState.x - camX) * 0.08;
        camY += (curState.y - camY) * 0.08;
        scale = 22.0;
    }}

    // ==========================================
    // DRAW GRAPH SCENE
    // ==========================================
    const dpr = window.devicePixelRatio || 1;
    ctx.save();
    ctx.scale(dpr, dpr);
    const viewW = canvas.width / dpr;
    const viewH = canvas.height / dpr;

    // 1. Sleek blueprint dark graph canvas
    ctx.fillStyle = '#060b13';
    ctx.fillRect(0, 0, viewW, viewH);

    // Subtle graph grid lines
    ctx.strokeStyle = '#0d1829';
    ctx.lineWidth = 1;
    const minGridX = Math.floor((camX - viewW / (2 * scale)) / 5.0) * 5.0;
    const maxGridX = Math.ceil((camX + viewW / (2 * scale)) / 5.0) * 5.0;
    for (let gx = minGridX; gx <= maxGridX; gx += 5.0) {{
        const [sx, _] = worldToScreen(gx, 0);
        ctx.beginPath();
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, viewH);
        ctx.stroke();
    }}
    const minGridY = Math.floor((camY - viewH / (2 * scale)) / 5.0) * 5.0;
    const maxGridY = Math.ceil((camY + viewH / (2 * scale)) / 5.0) * 5.0;
    for (let gy = minGridY; gy <= maxGridY; gy += 5.0) {{
        const [_, sy] = worldToScreen(0, gy);
        ctx.beginPath();
        ctx.moveTo(0, sy);
        ctx.lineTo(viewW, sy);
        ctx.stroke();
    }}

    // 2. STATIC STRUCTURE HAZARDS (Wellheads, Manifolds)
    if (DATA.structures) {{
        DATA.structures.forEach(st => {{
            const [sx, sy] = worldToScreen(st[0], st[1]);
            const sRad = (st[2] || 1.5) * scale;

            ctx.fillStyle = 'rgba(30, 41, 59, 0.7)';
            ctx.strokeStyle = '#475569';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(sx, sy, sRad, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            drawPillBadge(String(st[3]).toUpperCase(), sx, sy - sRad - 8, 'rgba(15, 23, 42, 0.85)', '#94a3b8', '#334155', 8);
        }});
    }}

    // 3. GRAPH EDGES (E: Mission Inspection Path Edges)
    if (DATA.edges && DATA.edges.length > 0) {{
        DATA.edges.forEach((edge, eIdx) => {{
            const [x1, y1] = worldToScreen(edge.p1[0], edge.p1[1]);
            const [x2, y2] = worldToScreen(edge.p2[0], edge.p2[1]);

            // Check if any dynamic obstacle is close to this edge
            let edgeAtRisk = false;
            for (let [_, opos] of Object.entries(curObs)) {{
                // Distance from point to line segment
                const l2 = Math.hypot(edge.p2[0] - edge.p1[0], edge.p2[1] - edge.p1[1]) ** 2;
                if (l2 > 0) {{
                    const t = Math.max(0, Math.min(1, ((opos[0] - edge.p1[0]) * (edge.p2[0] - edge.p1[0]) + (opos[1] - edge.p1[1]) * (edge.p2[1] - edge.p1[1])) / l2));
                    const projX = edge.p1[0] + t * (edge.p2[0] - edge.p1[0]);
                    const projY = edge.p1[1] + t * (edge.p2[1] - edge.p1[1]);
                    if (Math.hypot(opos[0] - projX, opos[1] - projY) < (curState.d_safe + 1.2)) {{
                        edgeAtRisk = true;
                    }}
                }}
            }}

            ctx.save();
            ctx.lineWidth = edgeAtRisk ? 3 : 2;
            ctx.strokeStyle = edgeAtRisk ? '#ef4444' : '#0284c7';
            if (edgeAtRisk) ctx.setLineDash([5, 4]);

            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            ctx.restore();

            // Edge distance label at exact midpoint
            const mx = (x1 + x2) / 2.0;
            const my = (y1 + y2) / 2.0;
            const edgeTag = edgeAtRisk ? `e(${{edge.from}},${{edge.to}}): CONFLICT` : `e(${{edge.from}},${{edge.to}}): ${{edge.dist}}m`;
            const edgeBg = edgeAtRisk ? 'rgba(127, 29, 29, 0.90)' : 'rgba(15, 23, 42, 0.85)';
            const edgeColor = edgeAtRisk ? '#fca5a5' : '#38bdf8';
            const edgeBorder = edgeAtRisk ? '#ef4444' : '#1e3a5f';
            drawPillBadge(edgeTag, mx, my, edgeBg, edgeColor, edgeBorder, 8);
        }});
    }}

    // 4. CERTIFIED RETURN PATH (Green Safe Return Edge back to Goal Node)
    if (DATA.return_path && DATA.return_path.length >= 2) {{
        const isCertValid = curState.valid && curState.margin > 0;
        const retColor = isCertValid ? '#10b981' : '#ef4444';
        
        ctx.save();
        ctx.strokeStyle = isCertValid ? 'rgba(16, 185, 129, 0.20)' : 'rgba(239, 68, 68, 0.20)';
        ctx.lineWidth = 6;
        ctx.beginPath();
        DATA.return_path.forEach((pt, i) => {{
            const [px, py] = worldToScreen(pt[0], pt[1]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }});
        ctx.stroke();

        ctx.strokeStyle = retColor;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
    }}

    // 5. AUV TRAJECTORY BREADCRUMB TRAIL
    if (trajectoryPoints.length >= 2) {{
        ctx.save();
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        trajectoryPoints.forEach((pt, i) => {{
            const [px, py] = worldToScreen(pt[0], pt[1]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }});
        ctx.stroke();
        ctx.restore();
    }}

    // 6. GRAPH VERTICES (V)
    // ----------------------------------------------------
    // Vertex A: START NODE (S)
    // ----------------------------------------------------
    if (DATA.start_node) {{
        const [sx0, sy0] = worldToScreen(DATA.start_node[0], DATA.start_node[1]);
        
        // Node halo
        ctx.fillStyle = 'rgba(16, 185, 129, 0.20)';
        ctx.beginPath();
        ctx.arc(sx0, sy0, 16, 0, Math.PI * 2);
        ctx.fill();

        // Node disc
        ctx.fillStyle = '#065f46';
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sx0, sy0, 10, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Node symbol
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText("S", sx0, sy0);

        // Node Pill Label
        drawPillBadge("START NODE", sx0, sy0 - 20, "rgba(6, 78, 59, 0.95)", "#6ee7b7", "#10b981", 9);
    }}

    // ----------------------------------------------------
    // Vertex B: GOAL NODE (G / Subsea Dock)
    // ----------------------------------------------------
    const [dx, dy] = worldToScreen(DATA.goal_node[0], DATA.goal_node[1]);
    const isDocked = (curState.mode === 'DOCKED') || (Math.hypot(curState.x - DATA.goal_node[0], curState.y - DATA.goal_node[1]) < 1.2);
    const dockRingCol = isDocked ? '#10b981' : '#f59e0b';
    
    // Target guidance perimeter
    ctx.fillStyle = isDocked ? 'rgba(16, 185, 129, 0.25)' : 'rgba(245, 158, 11, 0.15)';
    ctx.strokeStyle = dockRingCol;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(dx, dy, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Goal Node base
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(dx - 10, dy - 10, 20, 20);
    ctx.strokeRect(dx - 10, dy - 10, 20, 20);

    // Goal symbol
    ctx.fillStyle = dockRingCol;
    ctx.font = 'bold 11px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText("G", dx, dy);

    // Goal Node Pill Label
    const goalText = isDocked ? "GOAL NODE (Docked ✓)" : "GOAL NODE (Dock)";
    drawPillBadge(goalText, dx, dy - 24, "rgba(15, 23, 42, 0.95)", dockRingCol, dockRingCol, 9);

    // ----------------------------------------------------
    // Vertices C: INTERMEDIATE INSPECTION NODES (N1, N2, N3...)
    // ----------------------------------------------------
    if (DATA.waypoints) {{
        DATA.waypoints.forEach((wp, idx) => {{
            const [wx, wy] = worldToScreen(wp[0], wp[1]);
            const distToAuv = Math.hypot(curState.x - wp[0], curState.y - wp[1]);
            const isVisited = (curState.x > wp[0] + 0.5) || (distToAuv < 1.5);
            
            // Halo
            ctx.fillStyle = isVisited ? 'rgba(5, 150, 105, 0.20)' : 'rgba(14, 165, 233, 0.15)';
            ctx.beginPath();
            ctx.arc(wx, wy, 15, 0, Math.PI * 2);
            ctx.fill();

            // Vertex Circle
            ctx.fillStyle = isVisited ? '#065f46' : '#0f172a';
            ctx.strokeStyle = isVisited ? '#10b981' : '#0ea5e9';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(wx, wy, 10, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            // Inner label
            ctx.fillStyle = isVisited ? '#6ee7b7' : '#ffffff';
            ctx.font = 'bold 9px monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(isVisited ? "✓" : `N${{idx + 1}}`, wx, wy);

            // Node Pill Badge
            const nColor = isVisited ? '#10b981' : '#38bdf8';
            drawPillBadge(`NODE ${{idx + 1}}`, wx, wy - 19, "rgba(15, 23, 42, 0.92)", nColor, isVisited ? '#065f46' : '#1e3a5f', 9);
        }});
    }}

    // 7. DYNAMIC OBSTACLE ENTITY (Moving Crossing ROV)
    const [ax, ay] = worldToScreen(curState.x, curState.y);

    for (let [obsId, opos] of Object.entries(curObs)) {{
        const [ox, oy] = worldToScreen(opos[0], opos[1]);
        const obsRad = 1.5 * scale;

        // Obstacle hazard perimeter
        ctx.fillStyle = 'rgba(239, 68, 68, 0.15)';
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(ox, oy, obsRad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);

        // ROV Chassis Box
        ctx.fillStyle = '#dc2626';
        ctx.strokeStyle = '#7f1d1d';
        ctx.lineWidth = 1.5;
        ctx.fillRect(ox - 10, oy - 7, 20, 14);
        ctx.strokeRect(ox - 10, oy - 7, 20, 14);

        // Direction strobe
        ctx.fillStyle = '#fef08a';
        ctx.beginPath();
        ctx.arc(ox + 8, oy, 2.5, 0, Math.PI * 2);
        ctx.fill();

        // Obstacle label
        drawPillBadge("DYNAMIC OBSTACLE", ox, oy - 18, "rgba(69, 10, 10, 0.92)", "#fca5a5", "#ef4444", 8);

        // Distance vector line from Obstacle to AUV
        const distToAuv = Math.hypot(curState.x - opos[0], curState.y - opos[1]);
        if (distToAuv < 12.0) {{
            ctx.save();
            ctx.strokeStyle = distToAuv < curState.d_safe ? '#ef4444' : '#f59e0b';
            ctx.lineWidth = 1.2;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(ox, oy);
            ctx.stroke();
            ctx.restore();

            const mx = (ax + ox) / 2.0;
            const my = (ay + oy) / 2.0;
            drawPillBadge(`${{distToAuv.toFixed(1)}}m`, mx, my, 'rgba(15, 23, 42, 0.95)', distToAuv < curState.d_safe ? '#ef4444' : '#f59e0b', '#334155', 8);
        }}
    }}

    // 8. RESIDENT AUV (Graph Navigation Agent)
    const dSafePix = curState.d_safe * scale;
    const modeBorder = curState.mode === 'AVOID' ? '#ef4444' : (curState.mode === 'HOLD' || curState.mode === 'RETURN' ? '#f59e0b' : '#38bdf8');
    const modeFill = curState.mode === 'AVOID' ? 'rgba(239, 68, 68, 0.16)' : (curState.mode === 'HOLD' || curState.mode === 'RETURN' ? 'rgba(245, 158, 11, 0.14)' : 'rgba(56, 189, 248, 0.12)');

    // Dynamic Safety Zone Bubble (d_safe)
    ctx.fillStyle = modeFill;
    ctx.strokeStyle = modeBorder;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(ax, ay, dSafePix, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // AUV Vehicle Chassis
    ctx.save();
    ctx.translate(ax, ay);
    ctx.rotate(-curState.psi);

    // Torpedo Body
    ctx.fillStyle = '#f59e0b';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(0, 0, 12, 5, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Heading Arrow Vector
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(16, 0);
    ctx.stroke();

    ctx.restore();

    // Clean AUV Agent Status Pill (Positioned neatly above safety bubble)
    const auvStatus = `AUV: ${{curState.mode}} [d_safe: ${{curState.d_safe.toFixed(1)}}m]`;
    drawPillBadge(auvStatus, ax, ay - dSafePix - 10, 'rgba(15, 23, 42, 0.92)', modeBorder, modeBorder, 9);

    ctx.restore();
}}

requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    return html_code
