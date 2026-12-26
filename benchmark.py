"""Multi-map A* vs Dijkstra & closed-loop DWA dynamic obstacle avoidance benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from kinematics import DiffDriveConfig, RobotState, step_unicycle
from planners import DWAConfig, DWAController, DynamicObstacle, plan_astar, plan_dijkstra


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent


def inflate_grid(grid: np.ndarray, cells: int) -> np.ndarray:
    """Inflate binary occupancy grid by Chebyshev radius `cells` for collision-safe global planning."""
    if cells <= 0:
        return grid.copy()
    rows, cols = grid.shape
    out = grid.copy()
    occ_r, occ_c = np.nonzero(grid)
    for dr in range(-cells, cells + 1):
        for dc in range(-cells, cells + 1):
            rr = occ_r + dr
            cc = occ_c + dc
            valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
            out[rr[valid], cc[valid]] = 1
    return out


def make_corridor_map(size: int = 40) -> np.ndarray:
    g = np.zeros((size, size), dtype=np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    g[10, 4:28] = 1
    g[20, 12:36] = 1
    g[30, 4:26] = 1
    g[14:18, 22:25] = 1
    return g


def make_warehouse_map(size: int = 60) -> np.ndarray:
    g = np.zeros((size, size), dtype=np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    for r0 in (10, 24, 38, 48):
        for c0 in (8, 24, 40):
            g[r0 : r0 + 4, c0 : c0 + 10] = 1
    return g


def make_cluttered_map(size: int = 80, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = np.zeros((size, size), dtype=np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    for _ in range(38):
        h = int(rng.integers(3, 8))
        w = int(rng.integers(3, 8))
        r = int(rng.integers(3, size - h - 3))
        c = int(rng.integers(3, size - w - 3))
        g[r : r + h, c : c + w] = 1
    return g


def sample_valid_pairs(grid: np.ndarray, n_pairs: int, seed: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    free = np.argwhere(grid == 0)
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    min_dist = grid.shape[0] * 0.45
    attempts = 0
    while len(pairs) < n_pairs and attempts < 2000:
        attempts += 1
        i, j = rng.choice(len(free), size=2, replace=False)
        s = (int(free[i, 0]), int(free[i, 1]))
        t = (int(free[j, 0]), int(free[j, 1]))
        if math.hypot(s[0] - t[0], s[1] - t[1]) < min_dist:
            continue
        if plan_astar(grid, s, t).found:
            pairs.append((s, t))
    return pairs


def run_global_benchmark(resolution: float = 0.2) -> dict:
    maps = {
        "corridor_40x40": make_corridor_map(40),
        "warehouse_60x60": make_warehouse_map(60),
        "cluttered_80x80": make_cluttered_map(80, seed=42),
    }

    per_map = {}
    all_astar_ms: list[float] = []
    all_dijk_ms: list[float] = []
    all_astar_nodes: list[int] = []
    all_dijk_nodes: list[int] = []
    all_length_diffs: list[float] = []

    for idx, (name, raw_grid) in enumerate(maps.items()):
        inflated = inflate_grid(raw_grid, cells=1)
        pairs = sample_valid_pairs(inflated, n_pairs=10, seed=100 + idx)

        a_ms, d_ms, a_nodes, d_nodes, lengths = [], [], [], [], []
        for s, g in pairs:
            res_a = plan_astar(inflated, s, g, resolution=resolution)
            res_d = plan_dijkstra(inflated, s, g, resolution=resolution)
            assert res_a.found and res_d.found
            a_ms.append(res_a.runtime_ms)
            d_ms.append(res_d.runtime_ms)
            a_nodes.append(res_a.expanded_nodes)
            d_nodes.append(res_d.expanded_nodes)
            lengths.append(res_a.path_length_m)
            all_length_diffs.append(abs(res_a.path_length_m - res_d.path_length_m))

        all_astar_ms.extend(a_ms)
        all_dijk_ms.extend(d_ms)
        all_astar_nodes.extend(a_nodes)
        all_dijk_nodes.extend(d_nodes)

        per_map[name] = {
            "trials": len(pairs),
            "mean_path_length_m": round(float(np.mean(lengths)), 3),
            "astar_mean_ms": round(float(np.mean(a_ms)), 3),
            "dijkstra_mean_ms": round(float(np.mean(d_ms)), 3),
            "speedup_ratio": round(float(np.mean(d_ms) / max(np.mean(a_ms), 1e-6)), 2),
            "astar_mean_nodes": round(float(np.mean(a_nodes)), 1),
            "dijkstra_mean_nodes": round(float(np.mean(d_nodes)), 1),
            "node_reduction_pct": round((1.0 - float(np.mean(a_nodes)) / float(np.mean(d_nodes))) * 100.0, 2),
        }

    overall = {
        "total_trials": len(all_astar_ms),
        "astar_mean_ms": round(float(np.mean(all_astar_ms)), 3),
        "dijkstra_mean_ms": round(float(np.mean(all_dijk_ms)), 3),
        "speedup_ratio": round(float(np.mean(all_dijk_ms) / max(np.mean(all_astar_ms), 1e-6)), 2),
        "astar_mean_nodes": round(float(np.mean(all_astar_nodes)), 1),
        "dijkstra_mean_nodes": round(float(np.mean(all_dijk_nodes)), 1),
        "node_reduction_pct": round((1.0 - float(np.mean(all_astar_nodes)) / float(np.mean(all_dijk_nodes))) * 100.0, 2),
        "max_optimality_diff_m": round(float(np.max(all_length_diffs)), 6),
    }
    return {"overall": overall, "per_map": per_map}


def run_dwa_dynamic_benchmark(resolution: float = 0.2, n_episodes: int = 20) -> tuple[dict, dict]:
    raw_grid = make_warehouse_map(60)
    inflated = inflate_grid(raw_grid, cells=2)
    occ_r, occ_c = np.nonzero(raw_grid)
    static_obs_xy = np.column_stack([(occ_c + 0.5) * resolution, (occ_r + 0.5) * resolution])
    world_size = raw_grid.shape[0] * resolution

    rc = DiffDriveConfig()
    dc = DWAConfig()
    controller = DWAController(rc, dc)

    # Fixed realistic warehouse navigation routes + randomized dynamic obstacle crossings
    routes = [
        ((5, 5), (54, 54)),
        ((5, 54), (54, 5)),
        ((5, 19), (54, 36)),
        ((54, 19), (5, 36)),
        ((18, 5), (44, 54)),
        ((44, 5), (18, 54)),
        ((5, 35), (54, 19)),
        ((54, 54), (5, 18)),
        ((19, 54), (44, 5)),
        ((32, 5), (32, 54)),
    ]

    rng = np.random.default_rng(2026)
    success_count = 0
    collision_free_count = 0
    tracking_errors: list[float] = []
    max_errors: list[float] = []
    step_compute_ms: list[float] = []
    demo_bundle: dict = {}

    for ep in range(n_episodes):
        start_cell, goal_cell = routes[ep % len(routes)]
        plan = plan_astar(inflated, start_cell, goal_cell, resolution=resolution)
        assert plan.found
        path = plan.path_world

        # Initialize robot aligned with initial path tangent
        dx0 = path[min(2, len(path) - 1), 0] - path[0, 0]
        dy0 = path[min(2, len(path) - 1), 1] - path[0, 1]
        state = RobotState(x=float(path[0, 0]), y=float(path[0, 1]), theta=math.atan2(dy0, dx0))

        # Spawn 3 moving dynamic obstacles near the path corridor
        dyn_obs: list[DynamicObstacle] = []
        for k in range(3):
            frac = 0.25 + 0.25 * k
            mid_pt = path[int(frac * (len(path) - 1))]
            offset = rng.uniform(-0.8, 0.8, size=2)
            # Ensure obstacle starts safely away from start position
            ox = float(np.clip(mid_pt[0] + offset[0], 1.0, world_size - 1.0))
            oy = float(np.clip(mid_pt[1] + offset[1], 1.0, world_size - 1.0))
            if math.hypot(ox - state.x, oy - state.y) < 1.5:
                ox = float(np.clip(ox + 1.8, 1.0, world_size - 1.0))
            angle = float(rng.uniform(0, 2 * math.pi))
            speed = float(rng.uniform(0.22, 0.42))
            dyn_obs.append(DynamicObstacle(x=ox, y=oy, vx=speed * math.cos(angle), vy=speed * math.sin(angle)))

        traj = [(state.x, state.y)]
        dyn_start = [(o.x, o.y) for o in dyn_obs]
        ep_errors: list[float] = []
        collided = False
        reached = False

        for _ in range(420):  # up to 42 s simulated time
            cmd_v, cmd_w, comp_ms = controller.compute_velocity(
                state, path, static_obs_xy, dyn_obs, static_cell_radius=0.5 * resolution
            )
            step_compute_ms.append(comp_ms)
            state = step_unicycle(state, cmd_v, cmd_w, dc.dt, rc)
            for o in dyn_obs:
                o.step(dc.dt, (world_size, world_size))

            traj.append((state.x, state.y))

            # Cross-track error relative to global A* path
            pos = np.array([state.x, state.y])
            cte = float(np.min(np.linalg.norm(path - pos, axis=1)))
            ep_errors.append(cte)

            # Check collision against static and dynamic obstacles
            min_s = float(np.min(np.linalg.norm(static_obs_xy - pos, axis=1))) - (rc.robot_radius + 0.5 * resolution)
            min_d = min(math.hypot(state.x - o.x, state.y - o.y) - (rc.robot_radius + o.radius) for o in dyn_obs)
            if min_s < 0.0 or min_d < 0.0:
                collided = True

            if math.hypot(state.x - path[-1, 0], state.y - path[-1, 1]) <= 0.35:
                reached = True
                break

        if reached and not collided:
            success_count += 1
        if not collided:
            collision_free_count += 1
        tracking_errors.append(float(np.mean(ep_errors)))
        max_errors.append(float(np.max(ep_errors)))

        if ep == 0:
            demo_bundle = {
                "grid": raw_grid,
                "resolution": resolution,
                "global_path": path,
                "dwa_traj": np.array(traj),
                "dyn_start": dyn_start,
                "dyn_end": [(o.x, o.y) for o in dyn_obs],
            }

    mean_comp_ms = float(np.mean(step_compute_ms))
    summary = {
        "episodes": n_episodes,
        "dynamic_obstacles_per_episode": 3,
        "success_count": success_count,
        "success_rate_pct": round(success_count / n_episodes * 100.0, 1),
        "collision_free_count": collision_free_count,
        "collision_free_rate_pct": round(collision_free_count / n_episodes * 100.0, 1),
        "mean_cross_track_error_m": round(float(np.mean(tracking_errors)), 3),
        "mean_max_deviation_m": round(float(np.mean(max_errors)), 3),
        "dwa_mean_step_ms": round(mean_comp_ms, 2),
        "dwa_control_freq_hz": round(1000.0 / max(mean_comp_ms, 1e-6), 1),
    }
    return summary, demo_bundle


def save_svg_demo(demo: dict, out_path: Path) -> None:
    grid = demo["grid"]
    res = demo["resolution"]
    path = demo["global_path"]
    traj = demo["dwa_traj"]
    rows, cols = grid.shape
    scale = 10.0
    width = cols * scale
    height = rows * scale

    def to_px(xy: tuple[float, float]) -> tuple[float, float]:
        return xy[0] / res * scale, xy[1] / res * scale

    rects = []
    occ_r, occ_c = np.nonzero(grid)
    for r, c in zip(occ_r, occ_c):
        rects.append(f'<rect x="{c*scale:.1f}" y="{r*scale:.1f}" width="{scale:.1f}" height="{scale:.1f}" fill="#334155"/>')

    path_pts = " ".join(f"{to_px((p[0], p[1]))[0]:.1f},{to_px((p[0], p[1]))[1]:.1f}" for p in path)
    traj_pts = " ".join(f"{to_px((p[0], p[1]))[0]:.1f},{to_px((p[0], p[1]))[1]:.1f}" for p in traj)

    sx, sy = to_px((path[0, 0], path[0, 1]))
    gx, gy = to_px((path[-1, 0], path[-1, 1]))

    dyn_marks = []
    for p0, p1 in zip(demo["dyn_start"], demo["dyn_end"]):
        x0, y0 = to_px(p0)
        x1, y1 = to_px(p1)
        dyn_marks.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4,3"/>')
        dyn_marks.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="9" fill="#f59e0b" fill-opacity="0.7" stroke="#b45309" stroke-width="1.5"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" height="{height:.0f}">
  <rect width="100%" height="100%" fill="#f8fafc"/>
  {''.join(rects)}
  <polyline points="{path_pts}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="6,4"/>
  <polyline points="{traj_pts}" fill="none" stroke="#10b981" stroke-width="2.8"/>
  {''.join(dyn_marks)}
  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="7" fill="#16a34a" stroke="#ffffff" stroke-width="2"/>
  <circle cx="{gx:.1f}" cy="{gy:.1f}" r="7" fill="#dc2626" stroke="#ffffff" stroke-width="2"/>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    global_res = run_global_benchmark(resolution=0.2)
    dwa_res, demo = run_dwa_dynamic_benchmark(resolution=0.2, n_episodes=20)
    full = {"global_planning": global_res, "dwa_dynamic_avoidance": dwa_res}

    out_json = CODE_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    save_svg_demo(demo, CODE_DIR / "trajectory_demo.svg")

    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
