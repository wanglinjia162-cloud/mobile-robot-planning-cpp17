"""Global occupancy-grid planners (Dijkstra, A*) and DWA local dynamic obstacle avoidance."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from kinematics import DiffDriveConfig, RobotState, normalize_angle


SQRT2 = math.sqrt(2.0)
NEIGHBORS_8 = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, SQRT2),
    (-1, 1, SQRT2),
    (1, -1, SQRT2),
    (1, 1, SQRT2),
)


@dataclass
class GridPlanResult:
    found: bool
    path_cells: list[tuple[int, int]]
    path_world: np.ndarray          # Shape (N, 2) in meters
    path_length_m: float
    expanded_nodes: int
    runtime_ms: float


def _octile_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def _plan_grid_search(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution: float,
    use_heuristic: bool,
) -> GridPlanResult:
    """Unified 8-connected Dijkstra (use_heuristic=False) / A* (use_heuristic=True)."""
    t0 = time.perf_counter()
    rows, cols = grid.shape
    sr, sc = start
    gr, gc = goal

    if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
        return GridPlanResult(False, [], np.empty((0, 2)), 0.0, 0, (time.perf_counter() - t0) * 1000.0)
    if grid[sr, sc] != 0 or grid[gr, gc] != 0:
        return GridPlanResult(False, [], np.empty((0, 2)), 0.0, 0, (time.perf_counter() - t0) * 1000.0)

    g_score = np.full((rows, cols), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0
    closed = np.zeros((rows, cols), dtype=bool)
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    h0 = _octile_heuristic(start, goal) if use_heuristic else 0.0
    heap: list[tuple[float, float, int, int]] = [(h0, 0.0, sr, sc)]
    expanded = 0

    while heap:
        _, g_curr, r, c = heapq.heappop(heap)
        if closed[r, c]:
            continue
        closed[r, c] = True
        expanded += 1

        if r == gr and c == gc:
            # Reconstruct path
            cells: list[tuple[int, int]] = []
            cur = (gr, gc)
            while cur != start:
                cells.append(cur)
                cur = parent[cur]
            cells.append(start)
            cells.reverse()

            world_pts = np.array(
                [[(cc + 0.5) * resolution, (rr + 0.5) * resolution] for rr, cc in cells],
                dtype=np.float64,
            )
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            return GridPlanResult(
                found=True,
                path_cells=cells,
                path_world=world_pts,
                path_length_m=float(g_curr * resolution),
                expanded_nodes=expanded,
                runtime_ms=runtime_ms,
            )

        for dr, dc, step_cost in NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if closed[nr, nc] or grid[nr, nc] != 0:
                continue
            # Prevent diagonal corner-cutting through occupied cells
            if dr != 0 and dc != 0 and (grid[r + dr, c] != 0 or grid[r, c + dc] != 0):
                continue
            ng = g_curr + step_cost
            if ng < g_score[nr, nc]:
                g_score[nr, nc] = ng
                parent[(nr, nc)] = (r, c)
                h = _octile_heuristic((nr, nc), goal) if use_heuristic else 0.0
                heapq.heappush(heap, (ng + h, ng, nr, nc))

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return GridPlanResult(False, [], np.empty((0, 2)), 0.0, expanded, runtime_ms)


def plan_dijkstra(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution: float = 0.2,
) -> GridPlanResult:
    return _plan_grid_search(grid, start, goal, resolution, use_heuristic=False)


def plan_astar(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution: float = 0.2,
) -> GridPlanResult:
    return _plan_grid_search(grid, start, goal, resolution, use_heuristic=True)


@dataclass
class DynamicObstacle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.22

    def step(self, dt: float, bounds_xy: tuple[float, float]) -> None:
        nx = self.x + self.vx * dt
        ny = self.y + self.vy * dt
        max_x, max_y = bounds_xy
        if nx < self.radius + 0.4 or nx > max_x - self.radius - 0.4:
            self.vx = -self.vx
            nx = max(self.radius + 0.4, min(max_x - self.radius - 0.4, nx))
        if ny < self.radius + 0.4 or ny > max_y - self.radius - 0.4:
            self.vy = -self.vy
            ny = max(self.radius + 0.4, min(max_y - self.radius - 0.4, ny))
        self.x, self.y = nx, ny


@dataclass(frozen=True)
class DWAConfig:
    dt: float = 0.1
    predict_time: float = 1.3
    v_samples: int = 8
    w_samples: int = 17
    lookahead_dist: float = 1.35
    weight_heading: float = 1.6
    weight_clearance: float = 1.8
    weight_velocity: float = 1.1
    weight_path: float = 2.6
    safety_margin: float = 0.08


class DWAController:
    """Vectorized Dynamic Window Approach controller for differential-drive tracking & dynamic avoidance."""

    def __init__(self, robot_cfg: DiffDriveConfig, dwa_cfg: DWAConfig = DWAConfig()) -> None:
        self.robot_cfg = robot_cfg
        self.dwa_cfg = dwa_cfg
        self.horizon_steps = int(round(dwa_cfg.predict_time / dwa_cfg.dt))

    def _select_lookahead(self, pos: np.ndarray, path: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(path - pos, axis=1)
        nearest_idx = int(np.argmin(dists))
        # Walk along path arc-length (prevents cutting across warehouse corners)
        acc_dist = 0.0
        for idx in range(nearest_idx, len(path) - 1):
            acc_dist += float(np.linalg.norm(path[idx + 1] - path[idx]))
            if acc_dist >= self.dwa_cfg.lookahead_dist:
                return path[idx + 1]
        return path[-1]

    def compute_velocity(
        self,
        state: RobotState,
        global_path: np.ndarray,
        static_obs_xy: np.ndarray,
        dynamic_obstacles: list[DynamicObstacle],
        static_cell_radius: float = 0.12,
    ) -> tuple[float, float, float]:
        """Return (cmd_v, cmd_omega, compute_time_ms)."""
        t0 = time.perf_counter()
        rc = self.robot_cfg
        dc = self.dwa_cfg
        dt = dc.dt

        # Sample target velocity commands across full envelope and enforce true acceleration limits during rollout
        vs = np.linspace(rc.min_v, rc.max_v, dc.v_samples)
        ws = np.linspace(-rc.max_omega, rc.max_omega, dc.w_samples)
        vv, ww = np.meshgrid(vs, ws, indexing="ij")
        cand_v = vv.ravel()
        cand_w = ww.ravel()
        n_cand = cand_v.shape[0]

        # Vectorized kinodynamic rollout with acceleration saturation: shapes (n_cand, H)
        H = self.horizon_steps
        traj_x = np.empty((n_cand, H), dtype=np.float64)
        traj_y = np.empty((n_cand, H), dtype=np.float64)
        x = np.full(n_cand, state.x, dtype=np.float64)
        y = np.full(n_cand, state.y, dtype=np.float64)
        th = np.full(n_cand, state.theta, dtype=np.float64)
        v_cur = np.full(n_cand, state.v, dtype=np.float64)
        w_cur = np.full(n_cand, state.omega, dtype=np.float64)

        for k in range(H):
            v_cur = np.clip(cand_v, v_cur - rc.max_acc_v * dt, v_cur + rc.max_acc_v * dt)
            w_cur = np.clip(cand_w, w_cur - rc.max_acc_omega * dt, w_cur + rc.max_acc_omega * dt)
            th_mid = th + 0.5 * w_cur * dt
            x = x + v_cur * np.cos(th_mid) * dt
            y = y + v_cur * np.sin(th_mid) * dt
            th = th + w_cur * dt
            traj_x[:, k] = x
            traj_y[:, k] = y

        # Filter nearby static obstacles for fast clearance computation
        if len(static_obs_xy) > 0:
            near_mask = (
                (np.abs(static_obs_xy[:, 0] - state.x) <= 3.0)
                & (np.abs(static_obs_xy[:, 1] - state.y) <= 3.0)
            )
            near_static = static_obs_xy[near_mask]
        else:
            near_static = np.empty((0, 2), dtype=np.float64)

        min_clearance = np.full(n_cand, 2.5, dtype=np.float64)

        if len(near_static) > 0:
            # Evaluate every second step for speed + final step
            check_idx = list(range(0, H, 2))
            if (H - 1) not in check_idx:
                check_idx.append(H - 1)
            pts = np.stack([traj_x[:, check_idx], traj_y[:, check_idx]], axis=-1)  # (C, K, 2)
            diff = pts[:, :, None, :] - near_static[None, None, :, :]             # (C, K, M, 2)
            dist_static = np.sqrt(np.sum(diff * diff, axis=-1)) - (rc.robot_radius + static_cell_radius)
            min_clearance = np.minimum(min_clearance, np.min(dist_static, axis=(1, 2)))

        # Dynamic obstacle predicted trajectory clearance (with extended lookahead to prevent freezing in-lane)
        min_dyn_clearance = np.full(n_cand, 2.5, dtype=np.float64)
        if dynamic_obstacles:
            steps_t = np.arange(1, H + 1, dtype=np.float64) * dt  # (H,)
            # Extended post-horizon check (up to +1.5 s) catches oncoming obstacles hitting a stopped robot
            ext_t = np.arange(H + 1, H + 16, dtype=np.float64) * dt
            end_x_arr = traj_x[:, -1:]
            end_y_arr = traj_y[:, -1:]
            for obs in dynamic_obstacles:
                ox = obs.x + obs.vx * steps_t
                oy = obs.y + obs.vy * steps_t
                dx = traj_x - ox[None, :]
                dy = traj_y - oy[None, :]
                dist_dyn = np.sqrt(dx * dx + dy * dy) - (rc.robot_radius + obs.radius)

                # Check oncoming obstacle approaching robot's terminal pose
                ox_ext = obs.x + obs.vx * ext_t
                oy_ext = obs.y + obs.vy * ext_t
                dist_ext = np.hypot(end_x_arr - ox_ext[None, :], end_y_arr - oy_ext[None, :]) - (
                    rc.robot_radius + obs.radius
                )
                cand_dyn = np.minimum(np.min(dist_dyn, axis=1), np.min(dist_ext, axis=1))
                min_dyn_clearance = np.minimum(min_dyn_clearance, cand_dyn)
                min_clearance = np.minimum(min_clearance, min_dyn_clearance)

        # Dynamic-window braking-distance admissibility (classic Fox et al. DWA)
        # Ensure robot can still decelerate to stop before hitting closest obstacle on trajectory
        stopping_dist = (cand_v * cand_v) / (2.0 * max(rc.max_acc_v, 1e-6))
        feasible = (min_clearance > dc.safety_margin) & (min_clearance > 0.5 * stopping_dist)
        pos = np.array([state.x, state.y], dtype=np.float64)
        target = self._select_lookahead(pos, global_path)

        # Heading & distance to lookahead target at end of horizon
        end_x = traj_x[:, -1]
        end_y = traj_y[:, -1]
        end_th = np.arctan2(np.sin(th), np.cos(th))
        desired_angle = np.arctan2(target[1] - end_y, target[0] - end_x)
        heading_err = np.abs(np.arctan2(np.sin(desired_angle - end_th), np.cos(desired_angle - end_th)))
        heading_score = 1.0 - heading_err / math.pi

        # Path proximity score (distance from horizon endpoint to target)
        dist_to_target = np.hypot(target[0] - end_x, target[1] - end_y)
        path_score = -dist_to_target

        # Clearance score (stronger repulsion near dynamic obstacles)
        clearance_score = np.clip(min_clearance, 0.0, 1.4) / 1.4
        dyn_bonus = np.clip(min_dyn_clearance, 0.0, 1.2) / 1.2
        vel_score = cand_v / max(rc.max_v, 1e-6)

        total_score = (
            dc.weight_heading * heading_score
            + dc.weight_clearance * (0.5 * clearance_score + 0.5 * dyn_bonus)
            + dc.weight_velocity * vel_score
            + dc.weight_path * path_score
        )

        if np.any(feasible):
            masked_score = np.where(feasible, total_score, -1e9)
            best_idx = int(np.argmax(masked_score))
            cmd_v = float(cand_v[best_idx])
            cmd_w = float(cand_w[best_idx])
        else:
            # Evasive maneuver: choose trajectory maximizing obstacle clearance while braking
            best_idx = int(np.argmax(min_clearance))
            cmd_v = float(min(cand_v[best_idx], max(0.0, state.v - rc.max_acc_v * dt)))
            cmd_w = float(cand_w[best_idx])
            if abs(cmd_w) < 0.6:
                cmd_w = rc.max_omega if cmd_w >= 0 else -rc.max_omega

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return cmd_v, cmd_w, elapsed_ms
