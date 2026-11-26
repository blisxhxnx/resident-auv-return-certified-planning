"""Automated tests for dynamic replanning during simulated mission execution."""

import math
import unittest

from auv_pipeline_project.config import AUVConfig, PlanningConfig, SimulationConfig, WorldConfig
from auv_pipeline_project.environment.obstacles import ObstacleManager
from auv_pipeline_project.environment.ocean_currents import OceanCurrentField
from auv_pipeline_project.planning.graph import NavigationGraph
from auv_pipeline_project.planning.dijkstra import DijkstraPlanner
from auv_pipeline_project.planning.lpa_star import LPAStarPlanner
from auv_pipeline_project.planning.path_utils import smooth_waypoints, validate_path_collision_free
from auv_pipeline_project.simulation.auv_model import AUVModel
from auv_pipeline_project.simulation.auv_controller import AUVController, AUVState
from auv_pipeline_project.simulation.simulation_loop import SimulationEngine


class TestDynamicReplanning(unittest.TestCase):
    """Integration tests for dynamic replanning and mission execution."""

    def setUp(self):
        self.world_cfg = WorldConfig()
        self.plan_cfg = PlanningConfig()
        self.sim_cfg = SimulationConfig(gui=False, auto_trigger_replan=False)

    def test_full_mission_headless_with_replan(self):
        """Simulate a complete mission in headless mode where an obstacle is dropped mid-route."""
        engine = SimulationEngine(
            world_cfg=self.world_cfg,
            plan_cfg=self.plan_cfg,
            sim_cfg=self.sim_cfg,
            use_gui=False,
            interactive_dashboard=False
        )

        try:
            # Verify initial route
            self.assertTrue(engine.lpa_result.success)
            self.assertEqual(engine.controller.state, AUVState.NAVIGATING)
            initial_cost = engine.lpa_result.cost

            # Step forward 20 steps
            for _ in range(20):
                engine.step()

            # Dynamically place rock directly in front of the vehicle
            target_node = engine.active_path[engine.controller.current_wp_idx + 3]
            wx, wy = engine.graph.grid_to_world(target_node)
            engine.trigger_add_obstacle_on_route(wx, wy)

            # Check that replan occurred
            self.assertEqual(engine.replan_events_count, 1)
            self.assertTrue(engine.lpa_result.success)
            self.assertTrue(validate_path_collision_free(engine.active_path, engine.graph))
            self.assertGreater(engine.lpa_result.cost, initial_cost)

            # Continue simulating until AUV reaches destination
            arrived = False
            for _ in range(1600):
                engine.step()
                if engine.controller.state == AUVState.ARRIVED:
                    arrived = True
                    break

            self.assertTrue(arrived, "AUV should reach destination along the replanned route!")

        finally:
            engine.shutdown()

    def test_safety_clearance_enforcement(self):
        """Verify that path planner strictly respects safety clearance margins."""
        graph = NavigationGraph(self.world_cfg, self.plan_cfg)
        lpa = LPAStarPlanner(graph, heuristic_type="euclidean")

        start = graph.world_to_grid(*self.world_cfg.start_pos)
        goal = graph.world_to_grid(*self.world_cfg.goal_pos)
        res = lpa.plan_initial(start, goal)
        self.assertTrue(res.success)

        # For every node in path, distance to every obstacle must be > (radius + clearance - epsilon)
        for node in res.path:
            wx, wy = graph.grid_to_world(node)
            for obs in graph.obstacle_mgr.obstacles:
                dist = math.hypot(wx - obs.x, wy - obs.y)
                # Allow tiny numerical tolerance of 0.05m
                self.assertGreaterEqual(
                    dist,
                    obs.radius + graph.obstacle_mgr.safety_clearance - 0.05,
                    f"Node {node} at ({wx:.2f}, {wy:.2f}) violated clearance of obstacle {obs.id}!"
                )


if __name__ == "__main__":
    unittest.main()
