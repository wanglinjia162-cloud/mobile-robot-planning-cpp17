# Mobile Robot Path Planning & Dynamic Obstacle Avoidance (`mobile-robot-planning-cpp17`)

![CI](https://github.com/wanglinjia162-cloud/mobile-robot-planning-cpp17/actions/workflows/ci.yml/badge.svg)

Differential-drive mobile robot global planning (**8-connected corner-safe A\* / Dijkstra**) and local dynamic obstacle avoidance (**vectorized kinematic DWA**), implemented in both **Python (NumPy)** and a **Modern C++17 / CMake** high-performance port with apples-to-apples benchmarks and automated CI tests.

![Trajectory Demo](./trajectory_demo.svg)

## Architecture
- **Python Prototype (`kinematics.py`, `planners.py`, `benchmark.py`, `test_navigation.py`)**: Differential-drive kinematics, velocity/acceleration saturation, Octile A\* / Dijkstra, vectorized DWA with +1.5 s dynamic obstacle forward-horizon expansion and arc-length lookahead (**6/6 pytest passed, 92% coverage**).
- **Modern C++17 Port (`cpp/planner_core.hpp`, `cpp/test_cpp.cpp`, `cpp/benchmark_cpp.cpp`, `cpp/CMakeLists.txt`)**: Zero-dependency header-only C++17 core achieving **0.000000 m path deviation** against Python with **5/5 CTest unit tests** and zero compiler warnings (`-Wall -Wextra` / `/W4`).

## Verified Benchmarks

### 1. Python vs Modern C++17 (Same 30 Trials + 300 DWA Steps, `0.000000 m` Optimality Gap)
| Module | Python Runtime | C++17 (`-O3` / `/O2`) | Speedup | Control Rate / Deviation |
| :--- | :---: | :---: | :---: | :---: |
| **A\* Global Planning (30-trial mean)** | `2.0917 ms` | **`0.0716 ms`** | **`29.23x`** | `0.000000 m` diff |
| **Dijkstra Search (30-trial mean)** | `8.6783 ms` | **`0.2308 ms`** | **`37.61x`** | `0.000000 m` diff |
| **Kinematic DWA Control (300-step mean)** | `7.1633 ms` (NumPy) | **`1.6310 ms`** | **`4.39x`** | **`613.1 Hz`** |

### 2. Multi-Map Global Planning & Dynamic Warehouse Closed-Loop DWA (Python Baseline)
- **A\* vs Dijkstra (30 trials across 40x40, 60x60, 80x80 grids)**: **4.84x** average speedup (**6.96x** on 60x60 warehouse), **82.87%** fewer expanded nodes, **0.0 m** optimality gap.
- **Closed-Loop DWA (20 episodes x 3 moving obstacles)**: **100.0% collision-free (20/20)**, **90.0% goal success (18/20)**, `0.203 m` mean cross-track error, **120.5 Hz** real-time loop rate.

## Quick Start
```bash
# Python tests & benchmark
pip install numpy pytest pytest-cov
pytest -v --cov=kinematics --cov=planners test_navigation.py

# C++17 build & tests
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```
