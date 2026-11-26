"""Automated unit tests for Dijkstra's Algorithm implementation."""

import math
import unittest
from typing import Set, Tuple

from auv_pipeline_project.config import PlanningConfig, WorldConfig
from auv_pipeline_project.environment.obstacles import ObstacleManager
from auv_pipeline_project.environment.ocean_currents import OceanCurrentField
from auv_pipeline_project.planning.graph import NavigationGraph, Node
from auv_pipeline_project.planning.dijkstra import DijkstraPlanner
from auv_pipeline_project.planning.path_utils import validate_path_collision_free


class TestDijkstraPlanner(unittest.TestCase):
    """Test suite for Dijkstra's shortest path planner."""

    def setUp(self):
        self.world_cfg = WorldConfig(grid_width=15, grid_height=15, cell_size=1.0)
        self.plan_cfg = PlanningConfig(safety_clearance=0.4, prevent_corner_cutting=True)
        self.obs_mgr = ObstacleManager(safety_clearance=self.plan_cfg.safety_clearance)
        self.obs_mgr.obstacles.clear()  # Start with clean map for explicit tests
        self.curr_field = OceanCurrentField()
        self.curr_field.base_u = 0.0
        self.curr_field.base_v = 0.0
        self.curr_field.corridor_active = False

        self.graph = NavigationGraph(self.world_cfg, self.plan_cfg, self.curr_field, self.obs_mgr)
        self.planner = DijkstraPlanner(self.graph)

    def test_known_shortest_path_cost(self):
        """Test Dijkstra on a known grid where straight path has exact known cost."""
        start = (2, 2)
        goal = (8, 2)
        res = self.planner.plan(start, goal)

        self.assertTrue(res.success)
        self.assertEqual(res.path[0], start)
        self.assertEqual(res.path[-1], goal)
        self.assertAlmostEqual(res.cost, 6.0, places=4)
        self.assertEqual(len(res.path), 7)

    def test_start_equals_goal(self):
        """Test Dijkstra when start node is identical to goal node."""
        node = (5, 5)
        res = self.planner.plan(node, node)

        self.assertTrue(res.success)
        self.assertEqual(res.path, [node])
        self.assertEqual(res.cost, 0.0)
        self.assertEqual(res.expanded_nodes, 0)

    def test_unreachable_destination(self):
        """Test Dijkstra correctly returns failure and infinite cost when destination is surrounded."""
        goal = (7, 7)
        # Box in the goal node completely
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if (dx, dy) != (0, 0):
                    self.graph.blocked_nodes.add((goal[0] + dx, goal[1] + dy))
        # Update edge costs for blocked cells
        for b_node in list(self.graph.blocked_nodes):
            for nbr in self.graph.all_potential_neighbors(b_node):
                self.graph.edge_costs[(b_node, nbr)] = float('inf')
                self.graph.edge_costs[(nbr, b_node)] = float('inf')

        start = (1, 1)
        res = self.planner.plan(start, goal)

        self.assertFalse(res.success)
        self.assertEqual(res.cost, float('inf'))
        self.assertEqual(res.path, [])

    def test_prevent_diagonal_corner_cutting(self):
        """Verify that diagonal transitions cannot cut across adjacent obstacle corners."""
        # Setup: start at (0, 0), destination at (1, 1)
        # Block (1, 0) and (0, 1)
        self.graph.blocked_nodes.add((1, 0))
        self.graph.blocked_nodes.add((0, 1))

        # Direct diagonal transition from (0, 0) to (1, 1) must be rejected
        can_move = self.graph.can_transition((0, 0), (1, 1))
        self.assertFalse(can_move, "Diagonal transition must not cut through blocked corners!")

    def test_path_collision_avoidance(self):
        """Verify every node in the returned path avoids blocked obstacles."""
        # Place obstacle in middle
        self.obs_mgr.add_obstacle(5.0, 5.0, radius=1.0)
        self.graph.update_obstacles()

        start = (2, 5)
        goal = (8, 5)
        res = self.planner.plan(start, goal)

        self.assertTrue(res.success)
        self.assertTrue(validate_path_collision_free(res.path, self.graph))
        for node in res.path:
            self.assertNotIn(node, self.graph.blocked_nodes)

    def test_deterministic_results(self):
        """Verify planner returns identical paths and costs across repeated runs."""
        start = (1, 1)
        goal = (10, 10)
        res1 = self.planner.plan(start, goal)
        res2 = self.planner.plan(start, goal)

        self.assertEqual(res1.path, res2.path)
        self.assertAlmostEqual(res1.cost, res2.cost, places=6)
        self.assertEqual(res1.expanded_nodes, res2.expanded_nodes)


if __name__ == "__main__":
    unittest.main()
