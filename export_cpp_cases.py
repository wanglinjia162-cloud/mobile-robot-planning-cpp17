"""Export identical 30-trial maps + DWA scenario for exact Python vs C++17 apples-to-apples benchmark."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from benchmark import inflate_grid, make_cluttered_map, make_corridor_map, make_warehouse_map, sample_valid_pairs
from kinematics import DiffDriveConfig, RobotState
from planners import DWAConfig, DWAController, DynamicObstacle, plan_astar, plan_dijkstra


CODE_DIR = Path(__file__).resolve().parent
OUT_FILE = CODE_DIR / "cpp" / "cpp_cases.txt"


def main() -> None:
    resolution = 0.2
    maps = [
        ("corridor_40x40", make_corridor_map(40)),
        ("warehouse_60x60", make_warehouse_map(60)),
        ("cluttered_80x80", make_cluttered_map(80, seed=42)),
    ]

    lines: list[str] = [str(len(maps))]
    for idx, (name, raw_grid) in enumerate(maps):
        inflated = inflate_grid(raw_grid, cells=1)
        pairs = sample_valid_pairs(inflated, n_pairs=10, seed=100 + idx)
        rows, cols = inflated.shape
        lines.append(f"{name} {rows} {cols} {resolution} {len(pairs)}")
        lines.append(" ".join(str(int(v)) for v in inflated.ravel()))
        for s, g in pairs:
            ra = plan_astar(inflated, s, g, resolution=resolution)
            rd = plan_dijkstra(inflated, s, g, resolution=resolution)
            lines.append(f"{s[0]} {s[1]} {g[0]} {g[1]} {ra.path_length_m:.6f} {ra.runtime_ms:.6f} {rd.runtime_ms:.6f}")

    # Export identical warehouse DWA benchmark scenario (300 steps)
    raw_wh = make_warehouse_map(60)
    inflated_wh = inflate_grid(raw_wh, cells=2)
    occ_r, occ_c = np.nonzero(raw_wh)
    static_obs = np.column_stack([(occ_c + 0.5) * resolution, (occ_r + 0.5) * resolution])
    plan = plan_astar(inflated_wh, (5, 5), (54, 54), resolution=resolution)
    path = plan.path_world
    dyn = [
        DynamicObstacle(4.0, 4.2, 0.30, -0.25, 0.22),
        DynamicObstacle(6.5, 6.0, -0.28, 0.32, 0.22),
        DynamicObstacle(8.8, 8.5, 0.25, 0.22, 0.22),
    ]

    ctrl = DWAController(DiffDriveConfig(), DWAConfig())
    n_steps = 300
    t0 = time.perf_counter()
    for s in range(n_steps):
        pt = path[s % len(path)]
        st = RobotState(x=float(pt[0]), y=float(pt[1]), theta=0.78, v=0.45, omega=0.0)
        ctrl.compute_velocity(st, path, static_obs, dyn, static_cell_radius=0.5 * resolution)
    py_dwa_ms = (time.perf_counter() - t0) * 1000.0 / n_steps

    lines.append(f"{len(static_obs)} {len(path)} {len(dyn)} {n_steps} {py_dwa_ms:.6f}")
    for x, y in static_obs:
        lines.append(f"{x:.6f} {y:.6f}")
    for x, y in path:
        lines.append(f"{x:.6f} {y:.6f}")
    for o in dyn:
        lines.append(f"{o.x:.6f} {o.y:.6f} {o.vx:.6f} {o.vy:.6f} {o.radius:.6f}")

    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {OUT_FILE} ({len(lines)} lines), py_dwa_ms={py_dwa_ms:.3f}")


if __name__ == "__main__":
    main()
