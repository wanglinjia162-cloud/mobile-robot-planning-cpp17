"""Automated unit and regression test suite for differential-drive planning & DWA avoidance."""

from __future__ import annotations

import math
import unittest

import numpy as np

from kinematics import (
    DiffDriveConfig,
    RobotState,
    step_unicycle,
    twist_to_wheel_speeds,
    wheel_speeds_to_twist,
)
from planners import DWAConfig, DWAController, DynamicObstacle, plan_astar, plan_dijkstra


class TestDifferentialDriveKinematics(unittest.TestCase):
    def test_wheel_speed_roundtrip(self) -> None:
        cfg = DiffDriveConfig()
        for v, omega in [(0.0, 0.0), (0.8, 0.0), (0.5, 0.9), (0.3, -1.2)]:
            wl, wr = twist_to_wheel_speeds(v, omega, cfg)
            v2, w2 = wheel_speeds_to_twist(wl, wr, cfg)
            self.assertAlmostEqual(v, v2, places=9)
            self.assertAlmostEqual(omega, w2, places=9)

    def test_velocity_and_acceleration_saturation(self) -> None:
        cfg = DiffDriveConfig(max_v=1.0, max_omega=1.5, max_acc_v=0.5, max_acc_omega=2.0)
        s0 = RobotState(0.0, 0.0, 0.0, v=0.0, omega=0.0)
        s1 = step_unicycle(s0, cmd_v=5.0, cmd_omega=10.0, dt=0.1, cfg=cfg)
        self.assertAlmostEqual(s1.v, 0.05, places=9)
        self.assertAlmostEqual(s1.omega, 0.20, places=9)


class TestGlobalPlanners(unittest.TestCase):
    def test_start_equals_goal(self) -> None:
        g = np.zeros((10, 10), dtype=np.uint8)
        res = plan_astar(g, (2, 3), (2, 3), resolution=0.2)
        self.assertTrue(res.found)
        self.assertEqual(res.path_length_m, 0.0)
        self.assertEqual(len(res.path_cells), 1)

    def test_unreachable_goal_returns_false(self) -> None:
        g = np.zeros((15, 15), dtype=np.uint8)
        g[:, 7] = 1  # impenetrable wall
        self.assertFalse(plan_astar(g, (2, 2), (12, 12)).found)
        self.assertFalse(plan_dijkstra(g, (2, 2), (12, 12)).found)

    def test_astar_matches_dijkstra_exact_optimality_with_fewer_nodes(self) -> None:
        rng = np.random.default_rng(7)
        g = np.zeros((35, 35), dtype=np.uint8)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
        for _ in range(18):
            r = int(rng.integers(3, 30))
            c = int(rng.integers(3, 30))
            g[r : r + 3, c : c + 3] = 1
        g[2:5, 2:5] = 0
        g[30:33, 30:33] = 0

        res_a = plan_astar(g, (3, 3), (31, 31), resolution=0.2)
        res_d = plan_dijkstra(g, (3, 3), (31, 31), resolution=0.2)
        self.assertTrue(res_a.found and res_d.found)
        self.assertAlmostEqual(res_a.path_length_m, res_d.path_length_m, places=6)
        self.assertLess(res_a.expanded_nodes, res_d.expanded_nodes)


class TestDWADynamicAvoidance(unittest.TestCase):
    def test_dwa_reaches_goal_without_collision_against_oncoming_obstacle(self) -> None:
        rc = DiffDriveConfig()
        dc = DWAConfig()
        ctrl = DWAController(rc, dc)

        path = np.column_stack([np.linspace(1.0, 7.0, 31), np.full(31, 4.0)])
        state = RobotState(x=1.0, y=4.0, theta=0.0)
        obs = [DynamicObstacle(x=5.0, y=4.05, vx=-0.35, vy=0.0, radius=0.22)]
        static_obs = np.empty((0, 2), dtype=np.float64)

        reached = False
        min_sep = float("inf")
        for _ in range(150):
            v, w, _ = ctrl.compute_velocity(state, path, static_obs, obs)
            state = step_unicycle(state, v, w, dc.dt, rc)
            obs[0].step(dc.dt, (10.0, 10.0))
            sep = math.hypot(state.x - obs[0].x, state.y - obs[0].y) - (rc.robot_radius + obs[0].radius)
            min_sep = min(min_sep, sep)
            if math.hypot(state.x - 7.0, state.y - 4.0) <= 0.35:
                reached = True
                break

        self.assertTrue(reached, "DWA failed to reach goal")
        self.assertGreater(min_sep, 0.0, f"Collision detected (min_sep={min_sep:.4f} m)")


if __name__ == "__main__":
    unittest.main()
