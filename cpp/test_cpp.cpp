#include "planner_core.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace nav_cpp;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

static Grid2D make_empty_grid(int rows, int cols) {
    Grid2D g;
    g.rows = rows;
    g.cols = cols;
    g.data.assign(static_cast<size_t>(rows) * cols, 0);
    return g;
}

int main() {
    int passed = 0;

    // 1. A* matches Dijkstra exact optimal length & expands fewer nodes
    {
        auto g = make_empty_grid(40, 40);
        for (int i = 0; i < 40; ++i) {
            g.at(0, i) = g.at(39, i) = g.at(i, 0) = g.at(i, 39) = 1;
        }
        for (int c = 4; c < 28; ++c) g.at(15, c) = 1;
        auto ra = plan_astar(g, {3, 3}, {35, 35}, 0.2);
        auto rd = plan_dijkstra(g, {3, 3}, {35, 35}, 0.2);
        check(ra.found && rd.found, "both A* and Dijkstra must find path");
        check(std::abs(ra.path_length_m - rd.path_length_m) < 1e-6, "A* optimality gap must be 0.0m");
        check(ra.expanded_nodes < rd.expanded_nodes, "A* must expand fewer nodes than Dijkstra");
        ++passed;
        std::cout << "[PASS] test_astar_matches_dijkstra_optimality\n";
    }

    // 2. Corner-cutting prevention
    {
        auto g = make_empty_grid(5, 5);
        g.at(1, 2) = 1;
        g.at(2, 1) = 1;
        auto ra = plan_astar(g, {1, 1}, {2, 2}, 1.0);
        check(ra.found, "path around corner must exist");
        check(ra.path_length_m > 1.5, "must not cut diagonally between two blocked neighbors");
        ++passed;
        std::cout << "[PASS] test_corner_cutting_prevention\n";
    }

    // 3. Unreachable goal returns found=false cleanly
    {
        auto g = make_empty_grid(10, 10);
        for (int r = 0; r < 10; ++r) g.at(r, 5) = 1;
        auto ra = plan_astar(g, {2, 2}, {2, 8}, 0.2);
        check(!ra.found && ra.path_cells.empty(), "blocked wall must return found=false");
        ++passed;
        std::cout << "[PASS] test_unreachable_blocked_goal\n";
    }

    // 4. Invalid out-of-bounds / occupied start returns cleanly
    {
        auto g = make_empty_grid(8, 8);
        g.at(1, 1) = 1;
        check(!plan_astar(g, {1, 1}, {6, 6}, 0.2).found, "occupied start must fail safely");
        check(!plan_astar(g, {-1, 0}, {6, 6}, 0.2).found, "out-of-bounds start must fail safely");
        ++passed;
        std::cout << "[PASS] test_boundary_guards\n";
    }

    // 5. DWA avoids head-on dynamic obstacle without freezing in-lane
    {
        RobotState st{0.0, 0.0, 0.0, 0.5, 0.0};
        std::vector<Vec2> path = {{0.0, 0.0}, {2.0, 0.0}, {4.0, 0.0}, {6.0, 0.0}};
        std::vector<Vec2> statics;
        std::vector<DynamicObstacle> dyn = {DynamicObstacle{2.1, 0.0, -0.5, 0.0, 0.22}};
        auto cmd = compute_dwa_velocity(st, path, statics, dyn);
        check(std::abs(cmd.omega) > 0.2, "DWA must steer laterally away from head-on dynamic obstacle");
        check(cmd.compute_ms < 2.0, "C++17 DWA step must run well under 2ms");
        ++passed;
        std::cout << "[PASS] test_dwa_headon_evasive_steering (" << cmd.compute_ms << " ms)\n";
    }

    std::cout << "ALL " << passed << "/5 C++17 TESTS PASSED\n";
    return 0;
}
