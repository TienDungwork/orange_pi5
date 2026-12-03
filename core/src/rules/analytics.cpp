#include "analytics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aibox {

Heatmap::Heatmap(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("heatmap")) {}

void Heatmap::reset() {
    Rule::reset();
    last_now.reset();
}

int Heatmap::cell(const Obj& o) {
    double x = std::min(std::max(o.x + o.w / 2, 0.0), 0.999999);
    double y = std::min(std::max(o.y + o.h, 0.0), 0.999999);
    // NaN survives the clamps; Python's int(nan) raises ValueError (the rule's frame is dropped, logged)
    if (!std::isfinite(x) || !std::isfinite(y)) throw std::invalid_argument("heatmap: box coordinate is not a number");
    return static_cast<int>(y * GRID_H) * GRID_W + static_cast<int>(x * GRID_W);
}

std::vector<Event> Heatmap::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    double dt = !last_now ? 0.0 : std::min(max_gap_s, std::max(0.0, now - *last_now));
    last_now = now;
    if (dt <= 0) return {};
    HeatCells cells;
    for (const Obj& o : objs) {
        if (o.held) continue;
        if (polygon && !in_polygon({o.x + o.w / 2, o.y + o.h}, polygon)) continue;
        cells[o.cls][cell(o)] += dt;
    }
    frames += 1;
    seconds += dt;
    if (!cells.empty()) counters->add_heat(id, camera_id, ts_ms, {GRID_W, GRID_H}, cells);
    return {};
}

}  // namespace aibox
