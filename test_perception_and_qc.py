"""Automated tests for One-Euro Filter, IMU Quaternion Fusion, 3D Depth Metrics, and Teleop QC."""

from __future__ import annotations

import unittest

import numpy as np

from sensor_fusion_and_mocap import evaluate_depth_plane, quat_slerp, run_perception_benchmark
from teleop_qc import inspect_teleop_episode


class TestPerceptionAndQC(unittest.TestCase):
    def test_mocap_one_euro_and_imu_fusion_benchmarks(self) -> None:
        rep = run_perception_benchmark()
        self.assertGreater(rep["mocap_one_euro_21kpts"]["rmse_reduction_pct"], 25.0)
        self.assertGreater(rep["imu_quaternion_fusion_10s"]["drift_reduction_pct"], 80.0)
        self.assertGreater(rep["depth_camera_1500mm"]["fill_rate_pct"], 95.0)

        mid = quat_slerp(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 1.0, places=6)

    def test_teleop_qc_clean_and_corrupted_episodes(self) -> None:
        n = 120
        t_j = np.arange(n) / 30.0
        t_c = t_j + 0.008
        q_ok = np.sin(np.linspace(0, 1.5, n))[:, None] * np.array([0.3, 0.2, 0.4, 0.1, 0.2, 0.1])
        ok_res = inspect_teleop_episode(t_j, t_c, q_ok)
        self.assertTrue(ok_res["passed"])
        self.assertEqual(ok_res["issues"], [])

        # Inject NaN, sensor skew > 50 ms, dropped frame gap, joint limit exceedance, and spike
        t_j_bad = t_j.copy()
        t_j_bad[50:] += 0.12
        t_c_bad = t_c.copy()
        q_bad = q_ok.copy()
        q_bad[10, 0] = np.nan
        q_bad[20, 1] = 4.2
        bad_res = inspect_teleop_episode(t_j_bad, t_c_bad, q_bad)
        self.assertFalse(bad_res["passed"])
        joined = " ".join(bad_res["issues"])
        self.assertIn("non_finite_joint_values", joined)
        self.assertIn("sensor_time_skew", joined)
        self.assertIn("joint_limit_exceeded", joined)
        self.assertIn("abnormal_joint_spike", joined)


if __name__ == "__main__":
    unittest.main()
