// heatmap (port of runner/aibox_runner/rules/analytics.py): presence seconds per grid cell at each tracked object's
// ground point (bottom centre of the box), per class, into the per-minute counter buckets. No events.
#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "base.hpp"

namespace aibox {

class Heatmap : public Rule {
public:
    static constexpr int GRID_W = 48, GRID_H = 27;  // 16:9 cells (~40 px at 1080p)
    static constexpr double max_gap_s = 1.0;
    Heatmap(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::optional<double> last_now;
    long long frames = 0;
    double seconds = 0.0;
    static int cell(const Obj& o);
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
};

}  // namespace aibox
