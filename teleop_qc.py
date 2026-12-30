"""Embodied Robotics Multimodal Teleoperation Data Quality Control (QC) Inspector."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class QCThresholds:
    target_hz: float = 30.0
    max_frame_gap_ms: float = 55.0
    max_cam_joint_skew_ms: float = 50.0
    joint_limit_rad: float = 3.1416
    max_joint_jump_rad: float = 0.45
    max_drop_rate_pct: float = 2.0


def inspect_teleop_episode(
    joint_timestamps_s: np.ndarray,
    camera_timestamps_s: np.ndarray,
    qpos: np.ndarray,
    thresholds: QCThresholds | None = None,
) -> dict[str, Any]:
    """Validate multimodal embodied teleop episode (HDF5/LeRobot/rosbag extract) for data quality."""
    th = thresholds or QCThresholds()
    jt = np.asarray(joint_timestamps_s, dtype=np.float64)
    ct = np.asarray(camera_timestamps_s, dtype=np.float64)
    q = np.asarray(qpos, dtype=np.float64)

    issues: list[str] = []
    if len(jt) < 2 or len(ct) < 2:
        return {"passed": False, "issues": ["insufficient_frames"]}

    # 1. NaN / Inf check
    nan_count = int(np.sum(~np.isfinite(q)))
    if nan_count > 0:
        issues.append(f"non_finite_joint_values:{nan_count}")

    # 2. Frame drop / gap check
    dt_ms = np.diff(jt) * 1000.0
    dropped_frames = int(np.sum(dt_ms > th.max_frame_gap_ms))
    drop_rate_pct = dropped_frames / max(1, len(dt_ms)) * 100.0
    if drop_rate_pct > th.max_drop_rate_pct:
        issues.append(f"high_drop_rate:{drop_rate_pct:.2f}%")

    # 3. Camera-to-joint timestamp alignment skew
    n_sync = min(len(jt), len(ct))
    skew_ms = np.abs(jt[:n_sync] - ct[:n_sync]) * 1000.0
    max_skew_ms = float(np.max(skew_ms))
    skew_violations = int(np.sum(skew_ms > th.max_cam_joint_skew_ms))
    if skew_violations > 0:
        issues.append(f"sensor_time_skew_gt_{th.max_cam_joint_skew_ms}ms:{skew_violations}")

    # 4. Joint limit & abnormal spike (runaway/jitter) check
    finite_q = np.where(np.isfinite(q), q, 0.0)
    limit_violations = int(np.sum(np.abs(finite_q) > th.joint_limit_rad))
    if limit_violations > 0:
        issues.append(f"joint_limit_exceeded:{limit_violations}")

    dq_max = float(np.max(np.abs(np.diff(finite_q, axis=0))))
    if dq_max > th.max_joint_jump_rad:
        issues.append(f"abnormal_joint_spike:{dq_max:.3f}rad")

    return {
        "passed": len(issues) == 0,
        "frames": int(len(jt)),
        "mean_hz": round(1000.0 / max(float(np.mean(dt_ms)), 1e-6), 2),
        "dropped_frames": dropped_frames,
        "drop_rate_pct": round(drop_rate_pct, 2),
        "max_cam_joint_skew_ms": round(max_skew_ms, 2),
        "nan_count": nan_count,
        "limit_violations": limit_violations,
        "max_joint_jump_rad": round(dq_max, 4),
        "issues": issues,
    }


if __name__ == "__main__":
    n = 150
    t_j = np.arange(n) / 30.0
    t_c = t_j + 0.005
    q_clean = np.sin(np.linspace(0, 2, n))[:, None] * np.array([0.4, 0.3, 0.5, 0.2, 0.1, 0.2])
    print(json.dumps(inspect_teleop_episode(t_j, t_c, q_clean), indent=2))
