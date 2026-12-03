// Output box smoothing (One-Euro filter per track), shared by the engine and engine/tests/track_replay.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "common.hpp"

namespace aibox {

// One-Euro filter state of one track's output box (centre x, centre y, width, height).
struct BoxFilter {
    std::array<double, 4> x{};   // filtered cx, cy, w, h
    std::array<double, 2> dx{};  // filtered centre velocity (px/s)
    double t = 0;                // ms of the last sample
};

inline double euro_alpha(double cutoff_hz, double dt_s) {
    const double tau = 1.0 / (2.0 * M_PI * std::max(cutoff_hz, 1e-3));
    return 1.0 / (1.0 + tau / dt_s);
}

// raw box (xyxy) -> smoothed box (xyxy). First sample passes through.
inline std::array<float, 4> euro_step(BoxFilter& f, bool fresh, const std::array<float, 4>& b, double t_ms,
                                      const Options& o) {
    const std::array<double, 4> c{(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, double(b[2] - b[0]), double(b[3] - b[1])};
    if (fresh || o.smooth_pos_hz <= 0) {
        f.x = c;
        f.dx = {0, 0};
    } else {
        const double dt = std::clamp((t_ms - f.t) / 1000.0, 1e-3, 1.0);
        const double h = std::max(f.x[3], 1.0);
        const double ad = euro_alpha(o.smooth_dcut_hz, dt);
        for (int q = 0; q < 2; ++q) f.dx[q] = ad * (c[q] - f.x[q]) / dt + (1 - ad) * f.dx[q];
        const double speed = (std::abs(f.dx[0]) + std::abs(f.dx[1])) / h;  // box heights per second
        for (int q = 0; q < 4; ++q) {
            const double a = euro_alpha((q < 2 ? o.smooth_pos_hz : o.smooth_size_hz) + o.smooth_beta * speed, dt);
            f.x[q] = a * c[q] + (1 - a) * f.x[q];
        }
    }
    f.t = t_ms;
    return {float(f.x[0] - f.x[2] / 2), float(f.x[1] - f.x[3] / 2), float(f.x[0] + f.x[2] / 2), float(f.x[1] + f.x[3] / 2)};
}

}  // namespace aibox
