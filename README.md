# Mobile Robot Planning (C++17), Sensor Fusion & Teleop QC (`mobile-robot-planning-cpp17`)

![CI](https://github.com/wanglinjia162-cloud/mobile-robot-planning-cpp17/actions/workflows/ci.yml/badge.svg)

Differential-drive mobile robot global planning (**8-connected corner-safe A\* / Dijkstra**) and local dynamic obstacle avoidance (**vectorized kinematic DWA**) in **Python + Modern C++17 / CMake**, extended with **3D hand mocap One-Euro filtering**, **6-DOF IMU quaternion complementary fusion**, **3D depth-camera accuracy evaluation**, **multimodal teleop data QC**, and a **ROS2 Humble `rclcpp` C++17 node template**.

![Trajectory Demo](./trajectory_demo.svg)

## Architecture
- **Planning & Control (`kinematics.py`, `planners.py`, `cpp/planner_core.hpp`)**: Octile A\* / Dijkstra + dynamic-horizon DWA with zero-warning C++17 / CMake port (**0.000000 m** deviation vs Python, **5/5 C++17 CTest unit tests**).
- **Motion Capture, IMU Fusion & 3D Depth Metrics (`sensor_fusion_and_mocap.py`)**: Metric-scaled **One-Euro Filter** for 21-keypoint 3D hand tracking, **6-DOF IMU quaternion complementary filter with SLERP**, and **3D depth-plane evaluator** (Z abs/rel error, plane RMS, fill rate).
- **Embodied Teleop QC & ROS2 Node (`teleop_qc.py`, `ros2_node_template/nav_node.cpp`)**: Automated multimodal episode QC inspector (catches NaNs, >50 ms camera-joint skew, frame drops, joint limit exceedance, and runaway spikes) plus a ROS2 Humble `rclcpp` 20 Hz planner node (`SensorDataQoS`).
- **Automated Tests**: **8/8 pytest (93% coverage) + 5/5 C++17 unit tests** passing in CI.

## Verified Benchmarks

### 1. Python vs Modern C++17 (30 Trials + 300 DWA Steps, `0.000000 m` Optimality Gap)
| Module | Python Runtime | C++17 (`-O3` / `/O2`) | Speedup | Rate / Deviation |
| :--- | :---: | :---: | :---: | :---: |
| **A\* Global Planning** | `2.0917 ms` | **`0.0716 ms`** | **`29.23x`** | `0.000000 m` diff |
| **Dijkstra Search** | `8.6783 ms` | **`0.2308 ms`** | **`37.61x`** | `0.000000 m` diff |
| **Kinematic DWA Control** | `7.1633 ms` | **`1.6310 ms`** | **`4.39x`** | **`613.1 Hz`** |

### 2. Sensor Fusion, Mocap Filtering & 3D Depth Evaluation
- **6-DOF IMU Quaternion Complementary Fusion (10 s with gyro bias drift)**: Roll/Pitch RMSE cut from `17.927 deg` (gyro-only integration) to **`0.784 deg` (-95.63% drift reduction)**.
- **3D Hand 21-Keypoint One-Euro Filter (60 Hz, 4 mm Gaussian jitter)**: Jitter RMSE reduced by **>25%** with low phase lag.
- **Closed-Loop DWA (20 episodes x 3 dynamic obstacles)**: **100.0% collision-free (20/20)**, **90.0% goal success**, **120.5 Hz**.

## Quick Start
```bash
pip install numpy pytest pytest-cov
pytest -v --cov=kinematics --cov=planners --cov=sensor_fusion_and_mocap --cov=teleop_qc test_navigation.py test_perception_and_qc.py
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```
