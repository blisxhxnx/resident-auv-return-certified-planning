"""Automated unit tests for Lifelong Planning A* (LPA*) implementation."""

import math
import unittest
from typing import Set, Tuple

from auv_pipeline_project.config import PlanningConfig, WorldConfig
from auv_pipeline_project.environment.obstacles import ObstacleManager
from auv_pipeline_project.environment.ocean_currents import OceanCurrentField
from auv_pipeline_project.planning.graph import NavigationGraph, Node
from auv_pipeline_project.planning.dijkstra import DijkstraPlanner
from auv_pipeline_project.planning.lpa_star import LPAStarPlanner
from auv_pipeline_project.planning.path_utils import validate_path_collision_free


class TestLPAStarPlanner(unittest.TestCase):
    """Test suite for LPA* incremental path planning and state reuse."""

    def setUp(self):
        self.world_cfg = WorldConfig(grid_width=20, grid_height=20, cell_size=1.0)
        self.plan_cfg = PlanningConfig(safety_clearance=0.5, prevent_corner_cutting=True)
        self.obs_mgr = ObstacleManager(safety_clearance=self.plan_cfg.safety_clearance)
        self.obs_mgr.obstacles.clear()  # Clean map for deterministic testing
        self.curr_field = OceanCurrentField()
        self.curr_field.base_u = 0.2
        self.curr_field.base_v = 0.1
        self.curr_field.corridor_active = False

        self.graph = NavigationGraph(self.world_cfg, self.plan_cfg, self.curr_field, self.obs_mgr)
        self.dijkstra = DijkstraPlanner(self.graph)
        self.lpa = LPAStarPlanner(self.graph, heuristic_type="euclidean",
                                  min_cost_factor=self.curr_field.min_cost_factor)

    def test_initial_solution_matches_dijkstra(self):
        """Verify initial LPA* solution cost matches Dijkstra exactly on identical graph."""
        start = (2, 2)
        goal = (16, 16)
        d_res = self.dijkstra.plan(start, goal)
        lpa_res = self.lpa.plan_initial(start, goal)

        self.assertTrue(d_res.success)
        self.assertTrue(lpa_res.success)
        self.assertAlmostEqual(d_res.cost, lpa_res.cost, places=4,
                               msg="LPA* initial cost must match Dijkstra baseline!")
        self.assertTrue(validate_path_collision_free(lpa_res.path, self.graph))

    def test_start_equals_goal(self):
        """Verify LPA* behavior when start == goal."""
        node = (6, 6)
        res = self.lpa.plan_initial(node, node)

        self.assertTrue(res.success)
        self.assertEqual(res.path, [node])
        self.assertEqual(res.cost, 0.0)

    def test_unreachable_destination(self):
        """Verify LPA* returns infinite cost and failure when goal is blocked."""
        goal = (10, 10)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if (dx, dy) != (0, 0):
                    self.graph.blocked_nodes.add((goal[0] + dx, goal[1] + dy))
        for b_node in list(self.graph.blocked_nodes):
            for nbr in self.graph.all_potential_neighbors(b_node):
                self.graph.edge_costs[(b_node, nbr)] = float('inf')
                self.graph.edge_costs[(nbr, b_node)] = float('inf')

        res = self.lpa.plan_initial((1, 1), goal)
        self.assertFalse(res.success)
        self.assertEqual(res.cost, float('inf'))
        self.assertEqual(res.path, [])

    def test_obstacle_insertion_dynamic_replan(self):
        """Verify LPA* correctly replans detour when new obstacle blocks current route."""
        start = (2, 5)
        goal = (15, 5)
        init_res = self.lpa.plan_initial(start, goal)
        self.assertTrue(init_res.success)
        init_cost = init_res.cost

        # Insert rock in the middle of current route
        mid_node = init_res.path[len(init_res.path) // 2]
        wx, wy = self.graph.grid_to_world(mid_node)
        self.obs_mgr.add_obstacle(wx, wy, radius=1.0, is_dynamic=True)
        changed_edges = self.graph.update_obstacles()

        # Incremental replan
        replan_res = self.lpa.replan_incremental(changed_edges)

        self.assertTrue(replan_res.success)
        self.assertGreater(replan_res.cost, init_cost, "Detour around rock should increase path cost")
        self.assertTrue(validate_path_collision_free(replan_res.path, self.graph))
        self.assertNotIn(mid_node, replan_res.path)

        # Compare with Dijkstra fresh replan
        d_res = self.dijkstra.plan(start, goal)
        self.assertAlmostEqual(replan_res.cost, d_res.cost, places=4,
                               msg="LPA* replanned cost must match Dijkstra recomputed cost!")

    def test_obstacle_removal_dynamic_replan(self):
        """Verify LPA* discovers shorter path when an obstacle blocking a shortcut is removed."""
        start = (2, 5)
        goal = (15, 5)
        # Block straight corridor initially
        block_obs = self.obs_mgr.add_obstacle(8.0, 5.0, radius=1.5, is_dynamic=True)
        self.graph.update_obstacles()

        init_res = self.lpa.plan_initial(start, goal)
        self.assertTrue(init_res.success)
        detour_cost = init_res.cost

        # Remove obstacle
        self.obs_mgr.remove_obstacle(block_obs.id)
        changed_edges = self.graph.update_obstacles()

        # LPA* incremental update
        shortcut_res = self.lpa.replan_incremental(changed_edges)

        self.assertTrue(shortcut_res.success)
        self.assertLess(shortcut_res.cost, detour_cost, "Removing obstacle should allow lower-cost route")
        self.assertTrue(validate_path_collision_free(shortcut_res.path, self.graph))

        # Compare with Dijkstra
        d_res = self.dijkstra.plan(start, goal)
        self.assertAlmostEqual(shortcut_res.cost, d_res.cost, places=4)

    def test_state_reuse_preservation(self):
        """Verify that LPA* does NOT reinitialize all search state and expands fewer nodes on local changes."""
        start = (2, 2)
        goal = (18, 18)
        init_res = self.lpa.plan_initial(start, goal)
        initial_g_len = len(self.lpa.g)

        # Place single small obstacle near start
        self.obs_mgr.add_obstacle(6.0, 2.0, radius=0.6, is_dynamic=True)
        changed_edges = self.graph.update_obstacles()

        replan_res = self.lpa.replan_incremental(changed_edges)

        # The g dictionary must still contain the preserved vertices
        self.assertGreaterEqual(len(self.lpa.g), initial_g_len, "g-values must be retained across replanning")
        # Incremental expansions should be substantially less than total graph nodes (20x20 = 400)
        self.assertLess(replan_res.expanded_nodes, 400, "LPA* incremental should only expand affected local nodes")

    def test_edge_cost_change_replan(self):
        """Verify LPA* updates route when ocean current alters edge costs."""
        start = (2, 2)
        goal = (16, 16)
        self.lpa.plan_initial(start, goal)

        # Accelerate ocean current
        self.curr_field.base_u = 1.0
        self.curr_field.base_v = 0.5
        changed_edges = self.graph.update_ocean_currents()

        replan_res = self.lpa.replan_incremental(changed_edges)
        d_res = self.dijkstra.plan(start, goal)

        self.assertTrue(replan_res.success)
        self.assertAlmostEqual(replan_res.cost, d_res.cost, places=4,
                               msg="LPA* cost must match Dijkstra after current shift")


if __name__ == "__main__":
    unittest.main()
