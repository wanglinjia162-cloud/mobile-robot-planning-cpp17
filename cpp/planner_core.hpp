#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace nav_cpp {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSqrt2 = 1.41421356237309504880;

struct GridPlanResult {
    bool found = false;
    std::vector<std::pair<int, int>> path_cells;
    double path_length_m = 0.0;
    int expanded_nodes = 0;
    double runtime_ms = 0.0;
};

struct Grid2D {
    int rows = 0;
    int cols = 0;
    std::vector<uint8_t> data;

    uint8_t at(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
    uint8_t& at(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
};

inline double octile_heuristic(int r1, int c1, int r2, int c2) {
    const int dx = std::abs(r1 - r2);
    const int dy = std::abs(c1 - c2);
    return static_cast<double>(dx + dy) + (kSqrt2 - 2.0) * static_cast<double>(std::min(dx, dy));
}

inline GridPlanResult plan_grid_search(
    const Grid2D& grid,
    std::pair<int, int> start,
    std::pair<int, int> goal,
    double resolution,
    bool use_heuristic
) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    GridPlanResult res;

    const int rows = grid.rows;
    const int cols = grid.cols;
    const int sr = start.first, sc = start.second;
    const int gr = goal.first, gc = goal.second;
    if (sr < 0 || sr >= rows || sc < 0 || sc >= cols || gr < 0 || gr >= rows || gc < 0 || gc >= cols) {
        res.runtime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    if (grid.at(sr, sc) != 0 || grid.at(gr, gc) != 0) {
        res.runtime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    const int total = rows * cols;
    const double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> g_score(total, kInf);
    std::vector<uint8_t> closed(total, 0);
    std::vector<int> parent(total, -1);

    struct Node {
        double f;
        double g;
        int idx;
        bool operator>(const Node& o) const {
            if (f != o.f) return f > o.f;
            return g > o.g;
        }
    };

    const int start_idx = sr * cols + sc;
    const int goal_idx = gr * cols + gc;
    g_score[start_idx] = 0.0;

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    const double h0 = use_heuristic ? octile_heuristic(sr, sc, gr, gc) : 0.0;
    pq.push(Node{h0, 0.0, start_idx});

    static constexpr int kDr[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static constexpr int kDc[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static constexpr double kCost[8] = {1.0, 1.0, 1.0, 1.0, kSqrt2, kSqrt2, kSqrt2, kSqrt2};

    int expanded = 0;
    while (!pq.empty()) {
        const Node cur = pq.top();
        pq.pop();
        if (closed[cur.idx]) continue;
        closed[cur.idx] = 1;
        ++expanded;

        if (cur.idx == goal_idx) {
            std::vector<std::pair<int, int>> cells;
            int p = goal_idx;
            while (p != -1) {
                cells.emplace_back(p / cols, p % cols);
                if (p == start_idx) break;
                p = parent[p];
            }
            std::reverse(cells.begin(), cells.end());
            res.found = true;
            res.path_cells = std::move(cells);
            res.path_length_m = cur.g * resolution;
            res.expanded_nodes = expanded;
            res.runtime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return res;
        }

        const int r = cur.idx / cols;
        const int c = cur.idx % cols;
        for (int k = 0; k < 8; ++k) {
            const int nr = r + kDr[k];
            const int nc = c + kDc[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            const int nidx = nr * cols + nc;
            if (closed[nidx] || grid.data[nidx] != 0) continue;
            // Corner-cutting prevention matching Python reference
            if (kDr[k] != 0 && kDc[k] != 0) {
                if (grid.at(r + kDr[k], c) != 0 || grid.at(r, c + kDc[k]) != 0) continue;
            }
            const double ng = cur.g + kCost[k];
            if (ng < g_score[nidx]) {
                g_score[nidx] = ng;
                parent[nidx] = cur.idx;
                const double h = use_heuristic ? octile_heuristic(nr, nc, gr, gc) : 0.0;
                pq.push(Node{ng + h, ng, nidx});
            }
        }
    }

    res.expanded_nodes = expanded;
    res.runtime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

inline GridPlanResult plan_astar(const Grid2D& g, std::pair<int, int> s, std::pair<int, int> t, double res = 0.2) {
    return plan_grid_search(g, s, t, res, true);
}

inline GridPlanResult plan_dijkstra(const Grid2D& g, std::pair<int, int> s, std::pair<int, int> t, double res = 0.2) {
    return plan_grid_search(g, s, t, res, false);
}

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct RobotState {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double v = 0.0;
    double omega = 0.0;
};

struct DynamicObstacle {
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double radius = 0.22;
};

struct DWAParams {
    double min_v = 0.0;
    double max_v = 0.9;
    double max_omega = 1.8;
    double max_acc_v = 1.2;
    double max_acc_omega = 3.0;
    double robot_radius = 0.22;
    double dt = 0.1;
    int horizon_steps = 13;
    int v_samples = 8;
    int w_samples = 17;
    double lookahead_dist = 1.35;
    double weight_heading = 1.6;
    double weight_clearance = 1.8;
    double weight_velocity = 1.1;
    double weight_path = 2.6;
    double safety_margin = 0.08;
};

struct DWACommand {
    double v = 0.0;
    double omega = 0.0;
    double compute_ms = 0.0;
};

inline Vec2 select_lookahead(const RobotState& st, const std::vector<Vec2>& path, double lookahead_dist) {
    if (path.empty()) return Vec2{st.x, st.y};
    size_t nearest = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < path.size(); ++i) {
        const double dx = path[i].x - st.x;
        const double dy = path[i].y - st.y;
        const double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            nearest = i;
        }
    }
    double acc = 0.0;
    for (size_t i = nearest; i + 1 < path.size(); ++i) {
        acc += std::hypot(path[i + 1].x - path[i].x, path[i + 1].y - path[i].y);
        if (acc >= lookahead_dist) return path[i + 1];
    }
    return path.back();
}

inline DWACommand compute_dwa_velocity(
    const RobotState& state,
    const std::vector<Vec2>& global_path,
    const std::vector<Vec2>& static_obs,
    const std::vector<DynamicObstacle>& dyn_obs,
    const DWAParams& p = DWAParams{},
    double static_cell_radius = 0.10
) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    std::vector<Vec2> near_static;
    near_static.reserve(128);
    for (const auto& o : static_obs) {
        if (std::abs(o.x - state.x) <= 3.0 && std::abs(o.y - state.y) <= 3.0) {
            near_static.push_back(o);
        }
    }

    const Vec2 target = select_lookahead(state, global_path, p.lookahead_dist);
    const double static_r_sum = p.robot_radius + static_cell_radius;

    bool any_feasible = false;
    double best_score = -1e18;
    double best_v = 0.0, best_w = 0.0;

    double evasive_clr = -1e18;
    double evasive_v = 0.0, evasive_w = 0.0;

    const double dv = (p.v_samples > 1) ? (p.max_v - p.min_v) / (p.v_samples - 1) : 0.0;
    const double dw = (p.w_samples > 1) ? (2.0 * p.max_omega) / (p.w_samples - 1) : 0.0;

    double tx[32], ty[32];
    const int H = std::min(p.horizon_steps, 32);

    for (int iv = 0; iv < p.v_samples; ++iv) {
        const double cand_v = p.min_v + iv * dv;
        const double stopping_dist = (cand_v * cand_v) / (2.0 * std::max(p.max_acc_v, 1e-6));
        for (int iw = 0; iw < p.w_samples; ++iw) {
            const double cand_w = -p.max_omega + iw * dw;

            double x = state.x, y = state.y, th = state.theta;
            double v_cur = state.v, w_cur = state.omega;
            for (int k = 0; k < H; ++k) {
                v_cur = std::clamp(cand_v, v_cur - p.max_acc_v * p.dt, v_cur + p.max_acc_v * p.dt);
                w_cur = std::clamp(cand_w, w_cur - p.max_acc_omega * p.dt, w_cur + p.max_acc_omega * p.dt);
                const double th_mid = th + 0.5 * w_cur * p.dt;
                x += v_cur * std::cos(th_mid) * p.dt;
                y += v_cur * std::sin(th_mid) * p.dt;
                th += w_cur * p.dt;
                tx[k] = x;
                ty[k] = y;
            }

            double min_clr = 2.5;
            if (!near_static.empty()) {
                for (int k = 0; k < H; k += 2) {
                    const double px = tx[k], py = ty[k];
                    for (const auto& o : near_static) {
                        const double d = std::hypot(px - o.x, py - o.y) - static_r_sum;
                        if (d < min_clr) min_clr = d;
                    }
                }
                const double px = tx[H - 1], py = ty[H - 1];
                for (const auto& o : near_static) {
                    const double d = std::hypot(px - o.x, py - o.y) - static_r_sum;
                    if (d < min_clr) min_clr = d;
                }
            }

            double min_dyn = 2.5;
            for (const auto& obs : dyn_obs) {
                const double r_sum = p.robot_radius + obs.radius;
                for (int k = 0; k < H; ++k) {
                    const double t_step = (k + 1) * p.dt;
                    const double ox = obs.x + obs.vx * t_step;
                    const double oy = obs.y + obs.vy * t_step;
                    const double d = std::hypot(tx[k] - ox, ty[k] - oy) - r_sum;
                    if (d < min_dyn) min_dyn = d;
                }
                // Extended +1.5 s lookahead matching Python kinodynamic DWA
                const double ex = tx[H - 1], ey = ty[H - 1];
                for (int k = H + 1; k <= H + 15; ++k) {
                    const double t_step = k * p.dt;
                    const double ox = obs.x + obs.vx * t_step;
                    const double oy = obs.y + obs.vy * t_step;
                    const double d = std::hypot(ex - ox, ey - oy) - r_sum;
                    if (d < min_dyn) min_dyn = d;
                }
            }
            if (min_dyn < min_clr) min_clr = min_dyn;

            if (min_clr > evasive_clr) {
                evasive_clr = min_clr;
                evasive_v = cand_v;
                evasive_w = cand_w;
            }

            const bool feasible = (min_clr > p.safety_margin) && (min_clr > 0.5 * stopping_dist);
            if (!feasible) continue;

            const double end_x = tx[H - 1], end_y = ty[H - 1];
            const double end_th = std::atan2(std::sin(th), std::cos(th));
            const double desired = std::atan2(target.y - end_y, target.x - end_x);
            const double herr = std::abs(std::atan2(std::sin(desired - end_th), std::cos(desired - end_th)));
            const double heading_score = 1.0 - herr / kPi;
            const double path_score = -std::hypot(target.x - end_x, target.y - end_y);
            const double clr_score = std::clamp(min_clr, 0.0, 1.4) / 1.4;
            const double dyn_bonus = std::clamp(min_dyn, 0.0, 1.2) / 1.2;
            const double vel_score = cand_v / std::max(p.max_v, 1e-6);

            const double score =
                p.weight_heading * heading_score
                + p.weight_clearance * (0.5 * clr_score + 0.5 * dyn_bonus)
                + p.weight_velocity * vel_score
                + p.weight_path * path_score;

            if (!any_feasible || score > best_score) {
                any_feasible = true;
                best_score = score;
                best_v = cand_v;
                best_w = cand_w;
            }
        }
    }

    DWACommand cmd;
    if (any_feasible) {
        cmd.v = best_v;
        cmd.omega = best_w;
    } else {
        cmd.v = std::min(evasive_v, std::max(0.0, state.v - p.max_acc_v * p.dt));
        cmd.omega = evasive_w;
        if (std::abs(cmd.omega) < 0.6) {
            cmd.omega = (cmd.omega >= 0.0) ? p.max_omega : -p.max_omega;
        }
    }
    cmd.compute_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return cmd;
}

}  // namespace nav_cpp
