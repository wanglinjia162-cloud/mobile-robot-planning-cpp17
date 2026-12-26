"""Differential-drive mobile robot kinematics and dynamic constraints."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DiffDriveConfig:
    wheel_base: float = 0.42          # Distance between left and right wheels (m)
    wheel_radius: float = 0.08        # Wheel radius (m)
    robot_radius: float = 0.24        # Collision footprint radius (m)
    max_v: float = 1.0                # Max linear speed (m/s)
    min_v: float = 0.0                # Min linear speed (m/s)
    max_omega: float = 2.0            # Max angular speed (rad/s)
    max_acc_v: float = 1.2            # Max linear acceleration (m/s^2)
    max_acc_omega: float = 4.5        # Max angular acceleration (rad/s^2)


@dataclass
class RobotState:
    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def twist_to_wheel_speeds(v: float, omega: float, cfg: DiffDriveConfig) -> tuple[float, float]:
    """Convert body twist (v, omega) to left/right wheel angular speeds (rad/s)."""
    v_left = v - 0.5 * omega * cfg.wheel_base
    v_right = v + 0.5 * omega * cfg.wheel_base
    return v_left / cfg.wheel_radius, v_right / cfg.wheel_radius


def wheel_speeds_to_twist(w_left: float, w_right: float, cfg: DiffDriveConfig) -> tuple[float, float]:
    """Convert left/right wheel angular speeds (rad/s) to body twist (v, omega)."""
    v_left = w_left * cfg.wheel_radius
    v_right = w_right * cfg.wheel_radius
    v = 0.5 * (v_left + v_right)
    omega = (v_right - v_left) / cfg.wheel_base
    return v, omega


def step_unicycle(
    state: RobotState,
    cmd_v: float,
    cmd_omega: float,
    dt: float,
    cfg: DiffDriveConfig,
) -> RobotState:
    """Advance differential-drive robot state with velocity & acceleration saturation."""
    v_low = max(cfg.min_v, state.v - cfg.max_acc_v * dt)
    v_high = min(cfg.max_v, state.v + cfg.max_acc_v * dt)
    w_low = max(-cfg.max_omega, state.omega - cfg.max_acc_omega * dt)
    w_high = min(cfg.max_omega, state.omega + cfg.max_acc_omega * dt)

    v = clamp(cmd_v, v_low, v_high)
    omega = clamp(cmd_omega, w_low, w_high)

    # Midpoint integration for higher accuracy during curved motion
    theta_mid = state.theta + 0.5 * omega * dt
    x_next = state.x + v * math.cos(theta_mid) * dt
    y_next = state.y + v * math.sin(theta_mid) * dt
    theta_next = normalize_angle(state.theta + omega * dt)
    return RobotState(x=x_next, y=y_next, theta=theta_next, v=v, omega=omega)
