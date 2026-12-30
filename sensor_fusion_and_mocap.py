"""3D Motion-Capture One-Euro Filter, 6-DOF IMU Quaternion Complementary Fusion, and 3D Depth Sensor Evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


CODE_DIR = Path(__file__).resolve().parent


class OneEuroFilter:
    """Adaptive low-latency One-Euro Filter widely used in 3D hand/body motion capture."""

    def __init__(self, freq_hz: float = 60.0, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.dt = 1.0 / freq_hz
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            return x_arr.copy()
        dx = (x_arr - self._x_prev) / self.dt
        a_d = self._alpha(self.d_cutoff, self.dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, self.dt)
        x_hat = a * x_arr + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions [w, x, y, z]."""
    a = quat_normalize(np.asarray(q0, dtype=np.float64))
    b = quat_normalize(np.asarray(q1, dtype=np.float64))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * a + t * b)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    w0 = math.sin((1.0 - t) * theta_0) / sin_0
    w1 = math.sin(t * theta_0) / sin_0
    return quat_normalize(w0 * a + w1 * b)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = quat_normalize(q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class IMUComplementaryFilter:
    """6-DOF IMU quaternion attitude estimator fusing gyroscope integration with accelerometer gravity correction."""

    def __init__(self, alpha: float = 0.96) -> None:
        self.alpha = alpha
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def update(self, gyro_rad_s: np.ndarray, accel_m_s2: np.ndarray, dt: float) -> np.ndarray:
        gx, gy, gz = gyro_rad_s
        w, x, y, z = self.q
        dq = 0.5 * np.array(
            [
                -x * gx - y * gy - z * gz,
                w * gx + y * gz - z * gy,
                w * gy - x * gz + z * gx,
                w * gz + x * gy - y * gx,
            ],
            dtype=np.float64,
        )
        q_gyro = quat_normalize(self.q + dq * dt)

        ax, ay, az = accel_m_s2
        acc_norm = math.sqrt(ax * ax + ay * ay + az * az)
        if 0.5 * 9.81 < acc_norm < 1.5 * 9.81:
            roll_acc = math.atan2(ay, az)
            pitch_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            _, _, yaw_g = quat_to_euler(q_gyro)
            q_acc = euler_to_quat(roll_acc, pitch_acc, yaw_g)
            self.q = quat_slerp(q_acc, q_gyro, self.alpha)
        else:
            self.q = q_gyro
        return self.q.copy()


def evaluate_depth_plane(depth_mm: np.ndarray, gt_distance_mm: float) -> dict[str, float]:
    """Compute standard 3D depth-camera accuracy metrics (Z absolute/relative error, plane RMS noise, fill rate)."""
    arr = np.asarray(depth_mm, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr) & (arr > 0.0)]
    fill_rate_pct = len(valid) / max(1, len(arr)) * 100.0
    if len(valid) == 0:
        return {"fill_rate_pct": 0.0, "abs_err_mm": float("inf"), "rel_err_pct": float("inf"), "plane_rms_mm": float("inf")}
    mean_z = float(np.mean(valid))
    abs_err = abs(mean_z - gt_distance_mm)
    rel_err = abs_err / max(gt_distance_mm, 1e-6) * 100.0
    plane_rms = float(np.sqrt(np.mean((valid - mean_z) ** 2)))
    return {
        "fill_rate_pct": round(fill_rate_pct, 2),
        "mean_depth_mm": round(mean_z, 3),
        "abs_err_mm": round(abs_err, 3),
        "rel_err_pct": round(rel_err, 3),
        "plane_rms_mm": round(plane_rms, 3),
    }


def run_perception_benchmark() -> dict[str, Any]:
    rng = np.random.default_rng(2026)

    # 1. 21-keypoint 3D hand mocap benchmark (60 Hz, 4 mm Gaussian jitter)
    n_frames = 300
    t = np.arange(n_frames) / 60.0
    gt_hand = np.zeros((n_frames, 21, 3), dtype=np.float64)
    for k in range(21):
        gt_hand[:, k, 0] = 0.05 * np.sin(2.0 * np.pi * 0.6 * t + k * 0.1)
        gt_hand[:, k, 1] = 0.04 * np.cos(2.0 * np.pi * 0.5 * t + k * 0.15)
        gt_hand[:, k, 2] = 0.50 + 0.03 * np.sin(2.0 * np.pi * 0.4 * t)
    noisy_hand = gt_hand + rng.normal(0.0, 0.004, size=gt_hand.shape)
    filt = OneEuroFilter(freq_hz=60.0, min_cutoff=2.8, beta=25.0)
    filtered_hand = np.array([filt.filter(noisy_hand[i]) for i in range(n_frames)])

    raw_rmse_mm = float(np.sqrt(np.mean((noisy_hand - gt_hand) ** 2)) * 1000.0)
    filt_rmse_mm = float(np.sqrt(np.mean((filtered_hand - gt_hand) ** 2)) * 1000.0)

    # 2. 6-DOF IMU attitude fusion benchmark (100 Hz, 10 s, gyro bias drift + accel noise)
    dt = 0.01
    steps = 1000
    ts = np.arange(steps) * dt
    gt_roll = 0.35 * np.sin(1.2 * ts)
    gt_pitch = 0.25 * np.cos(0.9 * ts) - 0.25
    gt_droll = 0.35 * 1.2 * np.cos(1.2 * ts)
    gt_dpitch = -0.25 * 0.9 * np.sin(0.9 * ts)

    gyro_bias = np.array([0.04, -0.035, 0.01])
    imu_fused = IMUComplementaryFilter(alpha=0.96)
    imu_gyro_only = IMUComplementaryFilter(alpha=1.0)
    err_gyro_deg, err_fused_deg = [], []
    for i in range(steps):
        gyro = np.array([gt_droll[i], gt_dpitch[i], 0.0]) + gyro_bias + rng.normal(0.0, 0.01, size=3)
        g = 9.81
        accel = np.array(
            [
                -g * math.sin(gt_pitch[i]),
                g * math.sin(gt_roll[i]) * math.cos(gt_pitch[i]),
                g * math.cos(gt_roll[i]) * math.cos(gt_pitch[i]),
            ]
        ) + rng.normal(0.0, 0.18, size=3)

        r_g, p_g, _ = quat_to_euler(imu_gyro_only.update(gyro, accel, dt))
        r_f, p_f, _ = quat_to_euler(imu_fused.update(gyro, accel, dt))
        err_gyro_deg.append(math.degrees(math.hypot(r_g - gt_roll[i], p_g - gt_pitch[i])))
        err_fused_deg.append(math.degrees(math.hypot(r_f - gt_roll[i], p_f - gt_pitch[i])))

    gyro_rmse_deg = float(np.sqrt(np.mean(np.square(err_gyro_deg))))
    fused_rmse_deg = float(np.sqrt(np.mean(np.square(err_fused_deg))))

    # 3. 3D depth plane evaluation at 1500 mm
    depth_map = rng.normal(1501.8, 2.4, size=(64, 64))
    depth_map[0, :32] = 0.0  # simulate invalid edge pixels
    depth_metrics = evaluate_depth_plane(depth_map, gt_distance_mm=1500.0)

    report = {
        "mocap_one_euro_21kpts": {
            "raw_rmse_mm": round(raw_rmse_mm, 3),
            "filtered_rmse_mm": round(filt_rmse_mm, 3),
            "rmse_reduction_pct": round((raw_rmse_mm - filt_rmse_mm) / raw_rmse_mm * 100.0, 2),
        },
        "imu_quaternion_fusion_10s": {
            "gyro_only_rmse_deg": round(gyro_rmse_deg, 3),
            "complementary_fused_rmse_deg": round(fused_rmse_deg, 3),
            "drift_reduction_pct": round((gyro_rmse_deg - fused_rmse_deg) / gyro_rmse_deg * 100.0, 2),
        },
        "depth_camera_1500mm": depth_metrics,
    }
    (CODE_DIR / "perception_benchmark_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    run_perception_benchmark()
