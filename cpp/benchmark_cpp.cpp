#include "planner_core.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace nav_cpp;

int main(int argc, char** argv) {
    const std::string in_path = (argc > 1) ? argv[1] : "cpp_cases.txt";
    std::ifstream fin(in_path);
    if (!fin) {
        std::cerr << "Failed to open " << in_path << "\n";
        return 1;
    }

    int n_maps = 0;
    fin >> n_maps;

    double total_astar_ms = 0.0;
    double total_dijk_ms = 0.0;
    double py_total_astar_ms = 0.0;
    double py_total_dijk_ms = 0.0;
    double max_len_diff_vs_py = 0.0;
    int total_trials = 0;
    int total_astar_nodes = 0;
    int total_dijk_nodes = 0;

    constexpr int kRepeat = 20;

    for (int m = 0; m < n_maps; ++m) {
        std::string name;
        int rows = 0, cols = 0, n_pairs = 0;
        double res = 0.2;
        fin >> name >> rows >> cols >> res >> n_pairs;

        Grid2D g;
        g.rows = rows;
        g.cols = cols;
        g.data.resize(static_cast<size_t>(rows) * cols);
        for (int i = 0; i < rows * cols; ++i) {
            int val = 0;
            fin >> val;
            g.data[i] = static_cast<uint8_t>(val);
        }

        for (int p = 0; p < n_pairs; ++p) {
            int sr, sc, gr, gc;
            double py_len, py_a_ms, py_d_ms;
            fin >> sr >> sc >> gr >> gc >> py_len >> py_a_ms >> py_d_ms;

            GridPlanResult ra, rd;
            const auto t_a0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kRepeat; ++r) {
                ra = plan_astar(g, {sr, sc}, {gr, gc}, res);
            }
            const double a_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count() / kRepeat;

            const auto t_d0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kRepeat; ++r) {
                rd = plan_dijkstra(g, {sr, sc}, {gr, gc}, res);
            }
            const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count() / kRepeat;

            const double diff = std::abs(ra.path_length_m - py_len);
            if (diff > max_len_diff_vs_py) max_len_diff_vs_py = diff;

            total_astar_ms += a_ms;
            total_dijk_ms += d_ms;
            py_total_astar_ms += py_a_ms;
            py_total_dijk_ms += py_d_ms;
            total_astar_nodes += ra.expanded_nodes;
            total_dijk_nodes += rd.expanded_nodes;
            ++total_trials;
        }
    }

    // DWA same-scenario benchmark
    int n_static = 0, n_path = 0, n_dyn = 0, n_dwa_steps = 0;
    double py_dwa_step_ms = 0.0;
    fin >> n_static >> n_path >> n_dyn >> n_dwa_steps >> py_dwa_step_ms;

    std::vector<Vec2> statics(n_static), path(n_path);
    std::vector<DynamicObstacle> dyn(n_dyn);
    for (int i = 0; i < n_static; ++i) fin >> statics[i].x >> statics[i].y;
    for (int i = 0; i < n_path; ++i) fin >> path[i].x >> path[i].y;
    for (int i = 0; i < n_dyn; ++i) fin >> dyn[i].x >> dyn[i].y >> dyn[i].vx >> dyn[i].vy >> dyn[i].radius;

    RobotState st{path[0].x, path[0].y, 0.78, 0.45, 0.0};
    double dummy_sum = 0.0;
    const auto t_w0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_dwa_steps; ++s) {
        st.x = path[s % path.size()].x;
        st.y = path[s % path.size()].y;
        auto cmd = compute_dwa_velocity(st, path, statics, dyn);
        dummy_sum += cmd.v + cmd.omega;
    }
    const double cpp_dwa_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count() / n_dwa_steps;

    const double cpp_a_mean = total_astar_ms / total_trials;
    const double cpp_d_mean = total_dijk_ms / total_trials;
    const double py_a_mean = py_total_astar_ms / total_trials;
    const double py_d_mean = py_total_dijk_ms / total_trials;

    std::cout << std::fixed << std::setprecision(4)
              << "{\n"
              << "  \"trials\": " << total_trials << ",\n"
              << "  \"max_path_diff_cpp_vs_python_m\": " << std::setprecision(6) << max_len_diff_vs_py << ",\n"
              << std::setprecision(4)
              << "  \"python_astar_mean_ms\": " << py_a_mean << ",\n"
              << "  \"cpp17_astar_mean_ms\": " << cpp_a_mean << ",\n"
              << "  \"astar_cpp_vs_python_speedup\": " << std::setprecision(2) << (py_a_mean / cpp_a_mean) << ",\n"
              << std::setprecision(4)
              << "  \"python_dijkstra_mean_ms\": " << py_d_mean << ",\n"
              << "  \"cpp17_dijkstra_mean_ms\": " << cpp_d_mean << ",\n"
              << "  \"dijkstra_cpp_vs_python_speedup\": " << std::setprecision(2) << (py_d_mean / cpp_d_mean) << ",\n"
              << std::setprecision(4)
              << "  \"cpp17_astar_vs_dijkstra_speedup\": " << std::setprecision(2) << (cpp_d_mean / cpp_a_mean) << ",\n"
              << std::setprecision(4)
              << "  \"python_dwa_mean_step_ms\": " << py_dwa_step_ms << ",\n"
              << "  \"cpp17_dwa_mean_step_ms\": " << cpp_dwa_ms << ",\n"
              << "  \"dwa_cpp_vs_python_speedup\": " << std::setprecision(2) << (py_dwa_step_ms / cpp_dwa_ms) << ",\n"
              << "  \"cpp17_dwa_control_freq_hz\": " << std::setprecision(1) << (1000.0 / cpp_dwa_ms) << ",\n"
              << "  \"checksum\": " << std::setprecision(4) << dummy_sum << "\n"
              << "}\n";
    return 0;
}
