"""Tests for the graph-based live simulation (A*, LPA*, click-to-place obstacles, faults, certificate)."""

from __future__ import annotations

import json
import math
import urllib.request

import numpy as np
import pytest

from auv_pipeline_project.config import PlanningConfig, WorldConfig
from auv_pipeline_project.environment.obstacles import ObstacleManager
from auv_pipeline_project.planning.astar import AStarPlanner
from auv_pipeline_project.planning.dijkstra import DijkstraPlanner
from auv_pipeline_project.planning.graph import NavigationGraph, ReversedGraphView
from auv_pipeline_project.planning.lpa_star import LPAStarPlanner
from resident_auv.live.engine import LiveMissionEngine


# ----------------------------------------------------------------------------- graph algorithms
def _small_graph():
    obs = ObstacleManager(safety_clearance=0.5, use_default_obstacles=False)
    obs.add_obstacle(10.0, 6.0, radius=1.5)
    g = NavigationGraph(WorldConfig(x_min=0, x_max=24, y_min=0, y_max=14, cell_size=1.0, grid_width=25, grid_height=15),
                        PlanningConfig(), obstacle_manager=obs)
    return g, obs


def test_astar_matches_dijkstra_and_lpa_initial():
    g, _ = _small_graph()
    s, t = (1, 1), (22, 12)
    a = AStarPlanner(g, min_cost_factor=0.25).plan(s, t)
    d = DijkstraPlanner(g).plan(s, t)
    lpa = LPAStarPlanner(g, min_cost_factor=0.25).plan_initial(s, t)
    assert a.success and d.success and lpa.success
    assert math.isclose(a.cost, d.cost, rel_tol=1e-9) and math.isclose(a.cost, lpa.cost, rel_tol=1e-9)
    assert a.expanded_nodes <= d.expanded_nodes, "A* heuristic must not expand more than Dijkstra"
    assert not any(g.is_blocked(n) for n in a.path)


def test_reverse_lpa_incremental_replan_equals_fresh_search():
    g, obs = _small_graph()
    root, robot = (22, 12), (1, 1)
    lpa = LPAStarPlanner(ReversedGraphView(g), min_cost_factor=0.25)
    lpa.plan_initial(root, robot)
    obs.add_obstacle(15.0, 9.0, radius=2.0, is_dynamic=True)
    changed = g.update_obstacles()
    assert changed, "obstacle must change edge costs"
    res = lpa.replan_incremental(ReversedGraphView.reverse_changed_edges(changed))
    fresh = AStarPlanner(g, min_cost_factor=0.25).plan(robot, root)
    assert res.success and fresh.success
    assert math.isclose(res.cost, fresh.cost, rel_tol=1e-9), "LPA* incremental cost must equal fresh A*"
    assert res.affected_vertices > 0 and res.expanded_nodes == len(res.expanded_list)
    fwd = list(reversed(res.path))
    assert fwd[0] == robot and fwd[-1] == root and not any(g.is_blocked(n) for n in fwd)


def test_lpa_set_goal_moving_robot_keeps_optimality():
    g, _ = _small_graph()
    root = (22, 12)
    lpa = LPAStarPlanner(ReversedGraphView(g), min_cost_factor=0.25)
    lpa.plan_initial(root, (1, 1))
    for robot in [(3, 2), (6, 10), (18, 1)]:
        r = lpa.set_goal(robot)
        ref = AStarPlanner(g, min_cost_factor=0.25).plan(robot, root)
        assert math.isclose(r.cost, ref.cost, rel_tol=1e-9)


# ----------------------------------------------------------------------------- live engine
@pytest.fixture()
def engine():
    return LiveMissionEngine("s1", "proposed", 42)


def _run(e, n):
    for _ in range(n):
        e.step_once()


def test_initial_astar_plan_and_route_following(engine):
    s = engine.snapshot()
    assert s["plan"]["algorithm"] == "A*" and s["plan"]["match"] is True
    assert s["route"]["kind"] == "astar" and len(s["route"]["nodes"]) >= 2
    x0, y0 = engine.world.state.x, engine.world.state.y
    _run(engine, 60)
    assert math.hypot(engine.world.state.x - x0, engine.world.state.y - y0) > 3.0, "AUV must move along the route"


def test_obstacle_blocks_graph_and_triggers_lpa_replan(engine):
    _run(engine, 70)                                   # vehicle on the way, WP2 leg
    pts = engine.snapshot()["route"]["points"]
    tgt = engine.nav.leg_target
    p = next(q for q in pts if math.hypot(q[0] - tgt[0], q[1] - tgt[1]) > 5
             and math.hypot(q[0] - engine.world.state.x, q[1] - engine.world.state.y) > 4.5)
    r = engine.add_obstacle(p[0], p[1], 1.5)
    assert r["ok"] and r["blocked_vertices"] > 0 and r["replanned"] and r["route_invalidated"]
    s = engine.snapshot()
    node = engine.nav.graph.world_to_grid(*p)
    assert engine.nav.graph.node_index(node) in s["blocked_nodes"]
    assert s["plan"]["algorithm"] == "LPA*" and s["plan"]["match"] is True
    assert s["route"]["kind"] == "lpa" and s["invalidated"] is not None
    assert not set(s["route"]["nodes"]) & set(s["blocked_nodes"])
    # obstacle is physical in the simulator as well (collision checking / sonar)
    assert any(o.id == r["id"] for o in engine.world.obstacles.dynamic_obstacles)
    _run(engine, 150)
    assert not engine.world.collision_occurred


def test_multiple_obstacles_remove_and_clear(engine):
    ids = [engine.add_obstacle(x, y, 1.0)["id"] for x, y in [(20.0, -2.0), (30.0, 14.0), (8.0, 12.0)]]
    assert len(engine.user_obstacles) == 3
    blocked_3 = len(engine.nav.graph.blocked_nodes)
    r = engine.remove_obstacle(x=20.0, y=-2.0)
    assert r["ok"] and len(engine.user_obstacles) == 2
    assert len(engine.nav.graph.blocked_nodes) < blocked_3
    assert ids[0] not in [o.id for o in engine.world.obstacles.dynamic_obstacles]
    engine.clear_obstacles()
    assert not engine.user_obstacles and not engine.nav.operator_obstacles


def test_obstacle_rejected_on_vehicle_or_outside_domain(engine):
    assert not engine.add_obstacle(engine.world.state.x, engine.world.state.y, 1.5)["ok"]
    assert not engine.add_obstacle(500.0, 500.0, 1.5)["ok"]


def test_waypoint_inside_obstacle_is_skipped(engine):
    engine.add_obstacle(12.5, 5.0, 1.5)              # on top of WP1 (12, 5)
    _run(engine, 120)
    assert engine.planner.current_wp_idx >= 1
    assert any("skipped" in e["msg"] for e in engine.events)


def test_actuator_fault_updates_health_belief(engine):
    _run(engine, 30)
    engine.apply_live_settings({"actuator": {"scheduled": False, "manual": True, "thruster": 1,
                                             "severity": 0.2, "profile": "abrupt"}})
    assert engine.world.thrusters.true_health[1] == pytest.approx(1.0)   # applied at next step
    _run(engine, 100)
    assert engine.world.thrusters.true_health[1] == pytest.approx(0.2)
    s = engine.snapshot()
    assert s["faults"]["actuator"]["active"] and s["faults"]["actuator"]["thruster"] == 1
    assert s["health"]["mean"][1] < 0.6, "particle filter must track the injected loss"
    assert s["faults"]["actuator"]["detected"]
    engine.apply_live_settings({"actuator": {"manual": False, "scheduled": False}})
    assert np.allclose(engine.world.thrusters.true_health, 1.0)


def test_battery_degradation_reduces_energy_and_margin(engine):
    _run(engine, 20)
    e0 = engine.world.battery.remaining_energy
    m0 = engine.snapshot()["cert"]["margin_wh"]
    engine.apply_live_settings({"battery": {"enabled": True, "charge_loss": 0.4, "loss_multiplier": 2.0}})
    assert engine.world.battery.remaining_energy == pytest.approx(0.6 * e0)
    _run(engine, 10)
    s = engine.snapshot()
    assert s["battery"]["degraded"] and s["cert"]["margin_wh"] < m0 - 5.0
    assert s["battery"]["power_w"] >= 2.0 * 25.0 - 1e-6


def test_sensor_faults(engine):
    engine.apply_live_settings({"sensor": {"enabled": True, "type": "sonar", "severity": 1.0}})
    assert engine.world.sensors.config.sonar_max_range == pytest.approx(25.0 * 0.3)
    engine.apply_live_settings({"sensor": {"enabled": True, "type": "nav", "severity": 1.0}})
    assert engine.world.sensors.config.vel_noise_std == pytest.approx(0.02 * 10.0)
    assert engine.world.sensors.config.sonar_max_range == pytest.approx(25.0)
    engine.apply_live_settings({"sensor": {"enabled": False}})
    assert engine.world.sensors.config == engine.world.sensors.nominal_config


def test_return_certificate_reported(engine):
    _run(engine, 10)
    c = engine.snapshot()["cert"]
    assert c["enabled"] and c["valid"] and c["margin_wh"] > 0 and c["return_wh"] > 0
    assert len(c["path"]) >= 2 and c["path"][-1] == [0.0, 0.0]


def test_graph_layer_uses_no_simulator_truth(engine):
    """Navigation graph obstacles = map structures + operator reports only (no moving-obstacle truth)."""
    _run(engine, 150)                                  # crossing ROV is active from t = 10 s
    kinds = {o.shape_type for o in engine.nav.obstacle_mgr.obstacles}
    assert kinds <= {"wellhead", "manifold", "pipeline_support", "operator_reported"}


def test_s1_live_mission_docks(engine):
    _run(engine, 1200)
    assert engine.finished == "DOCKED"
    assert not engine.world.collision_occurred


def test_pause_resume_reset(engine):
    engine.start()
    assert engine.running
    engine.pause()
    assert not engine.running
    _run(engine, 5)
    engine.add_obstacle(30.0, 14.0, 1.0)
    engine.reset()
    s = engine.snapshot()
    assert s["t"] == 0.0 and not s["obstacles"]["user"] and s["route"]["kind"] == "astar"


def test_benchmark_hooks_default_to_original_behaviour():
    from resident_auv.experiments.baselines import get_planner_for_method
    from resident_auv.sim.battery import BatterySystem
    from resident_auv.sim.sensors import SensorSuite
    assert get_planner_for_method("proposed").route_target_fn is None
    b = BatterySystem()
    assert b.loss_multiplier == 1.0 and not b.degradation_active
    s = SensorSuite()
    assert s.config is s.nominal_config


# ----------------------------------------------------------------------------- HTTP service + analytics
def test_http_service_endpoints():
    from app.live_server import LiveService

    svc = LiveService(port=8890)
    try:
        def call(path, body=None):
            req = urllib.request.Request(svc.url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=20).read())

        g = call("/api/graph")
        assert g["W"] * g["H"] > 100 and len(g["edges"]) > 0
        assert call("/api/obstacles", {"op": "add", "x": 20.0, "y": 5.0, "radius": 1.5})["ok"]
        st = call("/api/state")
        assert len(st["obstacles"]["user"]) == 1 and st["plan"]["algorithm"] in ("LPA*", "A*")
        assert call("/api/control", {"action": "speed", "value": 2})["ok"]
        assert call("/api/faults", {"sensor": {"enabled": True, "type": "sonar", "severity": 0.5}})["ok"]
        assert call("/api/state")["faults"]["sensor"]["sonar"]
        assert call("/api/obstacles", {"op": "clear"})["ok"]
        html = urllib.request.urlopen(svc.url, timeout=20).read().decode("utf-8")
        assert "three.min.js" in html and "pickWorld" in html
    finally:
        svc.shutdown()


def test_four_analytics_figures(engine):
    from app.analytics import all_figures

    _run(engine, 80)
    engine.add_obstacle(30.0, 14.0, 1.0)
    figs = all_figures(engine.history_copy())
    assert len(figs) == 4
    for f in figs:
        assert f.layout.title.text and f.layout.xaxis.title.text and f.layout.yaxis.title.text
        assert len(f.data) >= 2


# ----------------------------------------------------------------------------- click-an-edge dynamic obstacles
def _idx(e, n):
    return n[1] * e.nav.width + n[0]


def _route_pairs(e):
    r = e.nav.route
    return {frozenset(p) for p in zip(r[:-1], r[1:])}


def test_graph_edge_closure_is_real_and_restorable():
    g, _ = _small_graph()
    u, v = (3, 3), (4, 3)
    c0 = (g.get_cost(u, v), g.get_cost(v, u))
    ch = g.set_edge_closed(u, v, True) + g.set_edge_closed(v, u, True)
    assert len(ch) == 2 and g.get_cost(u, v) == float("inf") and g.get_cost(v, u) == float("inf")
    assert v not in g.successors(u) and u not in g.successors(v)
    g.set_edge_closed(u, v, False); g.set_edge_closed(v, u, False)
    assert (g.get_cost(u, v), g.get_cost(v, u)) == c0, "restoring must reinstate the exact original costs"
    with pytest.raises(KeyError):
        g.set_edge_closed((0, 0), (5, 5), True)


def test_block_edge_on_route_replans_and_route_never_uses_it(engine):
    _run(engine, 70)
    r = engine.nav.route
    u, v = r[len(r) // 2], r[len(r) // 2 + 1]           # an edge on the current route, ahead of the AUV
    res = engine.block_edge(_idx(engine, u), _idx(engine, v))
    assert res["ok"] and res["on_route"] and res["replanned"] and res["route_changed"] and res["changed_edges"] == 2
    assert frozenset((u, v)) not in _route_pairs(engine)
    g = engine.nav.graph
    assert g.get_cost(u, v) == float("inf") and g.get_cost(v, u) == float("inf")
    s = engine.snapshot()
    assert s["plan"]["algorithm"] == "LPA*" and s["plan"]["match"] is True and s["route"]["kind"] == "lpa"
    msgs = " | ".join(e["msg"] for e in engine.events[-10:])
    for m in ("Dynamic obstacle introduced on edge", "Edge marked unavailable", "Current route affected",
              "LPA* incremental replanning initiated", "Alternative path found", "AUV following updated route"):
        assert m in msgs, m
    # every executed route afterwards avoids it (check at every step of the rest of the leg)
    for _ in range(200):
        engine.step_once()
        assert frozenset((u, v)) not in _route_pairs(engine)
    assert all(abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1 for a, b in zip(engine.nav.route[:-1], engine.nav.route[1:]))


def test_block_edge_off_route_records_without_route_change(engine):
    _run(engine, 30)
    before = list(engine.nav.route)
    res = engine.block_edge(_idx(engine, (24, 1)), _idx(engine, (25, 1)))   # far corner of the S1 lattice
    assert res["ok"] and not res["on_route"] and not res["route_changed"]
    assert engine.nav.route == before
    assert "Edge is not on the current route" in " | ".join(e["msg"] for e in engine.events[-6:])
    assert len(engine.snapshot()["closed_edges"]) == 1


def test_multiple_edge_closures_restore_and_structures_untouched(engine):
    structures_before = set(engine.nav.graph.blocked_nodes)
    pairs = [((5, 3), (6, 3)), ((6, 3), (7, 4)), ((10, 10), (10, 11))]
    for u, v in pairs:
        assert engine.block_edge(_idx(engine, u), _idx(engine, v))["ok"]
    assert len(engine.nav.manual_closures) == 3
    assert not engine.block_edge(_idx(engine, (6, 3)), _idx(engine, (5, 3)))["ok"], "duplicate closure refused"
    assert not engine.block_edge(_idx(engine, (1, 1)), _idx(engine, (5, 5)))["ok"], "non-adjacent vertices refused"
    assert engine.unblock_edge(_idx(engine, pairs[1][0]), _idx(engine, pairs[1][1]))["ok"]
    g = engine.nav.graph
    assert g.get_cost(*pairs[1]) < float("inf") and g.get_cost(*pairs[0]) == float("inf")
    assert len(engine.nav.manual_closures) == 2
    engine.clear_edge_closures()
    assert not engine.nav.manual_closures and not g.closed_edges
    assert set(engine.nav.graph.blocked_nodes) == structures_before, "map structures must stay blocked"


def test_closing_edge_under_the_auv_backs_off_and_never_traverses_it(engine):
    # run until the AUV is in the middle of a route edge
    for _ in range(400):
        engine.step_once()
        r = engine.nav.route
        if len(r) >= 2:
            (ax, ay), (bx, by) = engine.nav.node_xy(r[0]), engine.nav.node_xy(r[1])
            x, y = engine.world.state.x, engine.world.state.y
            dx, dy = bx - ax, by - ay
            sp = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
            if 0.3 < sp < 0.7 and abs((x - ax) * dy - (y - ay) * dx) / math.hypot(dx, dy) < 0.4:
                break
    # find the edge the vehicle is physically on (nearest vertex may be either end)
    pos = engine._nav_position()
    W = engine.nav.width
    best = None
    for a, b in zip(engine.nav.route[:-1], engine.nav.route[1:]):
        (ax, ay), (bx, by) = engine.nav.node_xy(a), engine.nav.node_xy(b)
        dx, dy = bx - ax, by - ay
        sp = ((pos[0] - ax) * dx + (pos[1] - ay) * dy) / (dx * dx + dy * dy)
        d = abs((pos[0] - ax) * dy - (pos[1] - ay) * dx) / math.hypot(dx, dy)
        if 0.12 < sp < 0.88 and d < 0.6:
            best = (a, b); break
    if best is None:   # vehicle sits between the previous vertex and route[0]
        pytest.skip("vehicle not on a route edge interior at sampling time")
    u, v = best
    res = engine.block_edge(_idx(engine, u), _idx(engine, v))
    assert res["ok"] and res["back_off_vertex"] is not None
    ahead = v if list(res["back_off_vertex"]) == list(u) else u
    assert engine.nav.route[0] == tuple(res["back_off_vertex"])
    (hx, hy) = engine.nav.node_xy(ahead)
    d0 = math.hypot(engine.world.state.x - hx, engine.world.state.y - hy)
    for _ in range(150):
        engine.step_once()
        assert frozenset((u, v)) not in _route_pairs(engine)
    # the vehicle never completed the closed edge (did not arrive at its far end by following it)
    xs = np.array(engine.history["x"][-150:]); ys = np.array(engine.history["y"][-150:])
    (ux_, uy_), (vx_, vy_) = engine.nav.node_xy(u), engine.nav.node_xy(v)
    sdx, sdy = vx_ - ux_, vy_ - uy_
    on_seg = np.abs((xs - ux_) * sdy - (ys - uy_) * sdx) / math.hypot(sdx, sdy) < 0.3
    near_far_end = np.hypot(xs - hx, ys - hy) < 0.3
    assert not np.any(on_seg & near_far_end), "AUV must not run along the closed edge to its far end"


def test_edge_api_while_running_and_paused():
    from app.live_server import LiveService
    svc = LiveService(port=8891)
    try:
        def call(path, body=None):
            req = urllib.request.Request(svc.url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        W = call("/api/graph")["W"]
        call("/api/control", {"action": "speed", "value": 4}); call("/api/control", {"action": "start"})
        r1 = call("/api/edges", {"op": "block", "a": 1 * W + 20, "b": 1 * W + 21})       # running
        call("/api/control", {"action": "pause"})
        r2 = call("/api/edges", {"op": "toggle", "a": 12 * W + 2, "b": 13 * W + 3})      # paused, diagonal
        assert r1["ok"] and r2["ok"]
        st = call("/api/state")
        assert len(st["closed_edges"]) == 2 and not st["running"]
        assert call("/api/edges", {"op": "toggle", "a": 12 * W + 2, "b": 13 * W + 3})["ok"]   # toggle restores
        assert len(call("/api/state")["closed_edges"]) == 1
        assert call("/api/edges", {"op": "clear"})["restored"] == 1
    finally:
        svc.shutdown()
