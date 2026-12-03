// crowd_count, line_cross, staff_absent, fire_smoke (port of runner/aibox_runner/rules/counting.py) and the shared
// LineCrosser (line_cross, vehicle_access, tailgating).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base.hpp"

namespace aibox {

bool cfg_bool(const json& cfg, const char* key, bool def);  // bool(cfg.get(key, def))
std::optional<BBox> union_box(const std::vector<Obj>& objs);  // _union: clamped union of the boxes
std::string mmss(double s);                                   // 75 -> "01:15"
// counter() of the line rules: today's {"values": {"in", "out"}, "classes": {cls: {"in", "out"}}} (in = A->B)
json line_counter(CounterStore& counters, const json& rule_id, long long ts_ms);

class CrowdCount : public Rule {
public:
    static constexpr double under_grace_s = 2.5;  // a missed detection or two does not restart the sustain timer
    CrowdCount(const json& rule, std::shared_ptr<RuleContext> ctx);
    int max_count;
    double min_duration_s;
    int count = 0;
    std::optional<double> over_since, under_since;
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    json counter() const override { return {{"values", {{"count", count}, {"max", max_count}}}}; }
};

// Crossings of the A-B segment by the anchor (unsmoothed box centre), one side state per track (2026-11-20 rework):
// the track's side is the side it was last confirmed on (a new track: the side of its first box >= trigger_margin from
// the line). A crossing is the side changing: trigger_margin past the line on the other side for settle_frames frames
// AND clearly over (>= hysteresis) or still over (also within trigger_margin) after confirm_s - so jitter / swaying on
// the line (within hysteresis) never counts, and the crossings of one track always alternate a_to_b / b_to_a (net
// in - out stays right for a person dithering on the line or stepping over and back; before, a bounce back within
// rebounce_s was dropped while the track was re-armed on the old side, and its next forward step counted again: in 6 /
// out 0). A track lost while settled on the other side (it walked out of view / was occluded just past the line)
// completes its crossing after cross_lost_s (flush_lost). A new track continuing a lost one takes over its side
// (inherit: ID switch at the line). Held boxes never cross.
class LineCrosser {
public:
    LineCrosser(std::optional<Line> line, const json& cfg);
    std::optional<Line> line;
    double margin, trigger, confirm_s, lost_s;
    int settle;
    struct Side {
        bool right;  // true = right of A->B (side() > 0, the B side)
        Point p;     // the track's last point on that side >= trigger_margin from the line
    };
    struct Pending {
        int n;         // consecutive frames past trigger_margin on the other side
        double since;  // first of them (s)
        double last_t; // newest of them (s)
        Point p;       // newest point
    };
    OrderedDict<TrackKey, Side> armed;  // the track's confirmed side
    OrderedDict<TrackKey, Pending> pending;
    OrderedDict<TrackKey, double> crossed_at;
    OrderedDict<TrackKey, std::string> last_dir;  // direction of the track's last crossing (same keys as crossed_at)
    // "a_to_b" | "b_to_a" when this frame completes a crossing of track o, else ""
    std::string update(const Obj& o, double now);
    // crossings completed by tracks not in `present` that were settled on the other side when last seen >= lost_s ago
    std::vector<std::pair<TrackKey, std::string>> flush_lost(const std::set<TrackKey>& present, double now);
    bool knows(const TrackKey& k) const { return armed.contains(k) || pending.contains(k); }
    void inherit(const TrackKey& from, const TrackKey& to);  // `to` takes over the side state of `from`
    void forget(const std::set<TrackKey>& live);  // drop the state of tracks not in live
    // Rule::box_facts of the line functions: {"dir": "a_to_b" | "b_to_a"} once the track crossed, else null
    json facts(const TrackKey& k) const;

private:
    double len_;
    std::string confirm(const TrackKey& k, bool right, Point p, double now);
};

// A track new to `crosser`: take over the side state of the track it continues (Rule::predecessor + same_object: lost
// < 1 s, same box size, within a quarter box), so an ID switch at the line neither loses nor double counts the crossing
void inherit_crossing(Rule& r, LineCrosser& crosser, const Obj& o, double now, const std::set<TrackKey>& present);

std::set<TrackKey> seen_keys(const OrderedDict<TrackKey, double>& seen);

class LineCross : public Rule {
public:
    static constexpr double flash_s = 2.0;
    LineCross(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::string direction;
    bool wrong_way;
    // config.create_events (2026-11-20, web / API): true = an event per crossing (spaced per track by cooldown_s);
    // missing / false = count only (counters, LiveView counts, reports unchanged, no event per crossing). Wrong-way
    // alerts (wrong_way with direction a_to_b / b_to_a) always create their event.
    bool create_events;
    std::map<std::string, long long> counts;  // a_to_b / b_to_a
    std::map<std::string, std::map<std::string, long long>> class_counts;
    LineCrosser crosser;
    OrderedDict<TrackKey, double> flash;
    long long last_ts = 0;
    size_t state_size() const override {
        return Rule::state_size() + flash.size() + crosser.armed.size() + crosser.pending.size() + crosser.crossed_at.size();
    }
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    json shapes() const override;
    json counter() const override;
    json box_facts(const TrackKey& k, long long) const override { return crosser.facts(k); }

protected:
    std::vector<Event> gc(double now, long long ts_ms) override;
    void drop_track_state(const TrackKey& k) override { flash.erase(k); }
    void clear_track_state() override { flash.clear(); }

private:
    void on_cross(const Obj& o, const std::string& d, long long ts_ms, double now, std::vector<Event>& events);
};

class StaffAbsent : public Rule {
public:
    StaffAbsent(const json& rule, std::shared_ptr<RuleContext> ctx);
    int min_people;
    double absent_s, present_s;
    bool report_return;
    int count = 0;
    std::optional<double> absent_since, present_since;
    double absent_for = 0.0;  // s the post has been unattended (0 = attended), for counter()
    bool alerted = false;
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    json shapes() const override;
    json counter() const override;
};

class FireSmoke : public Rule {
public:
    // bound (C3): detections remembered within window_s (15 fps x 60 s = 900; Python: unbounded list). min_frames is
    // capped to it (a larger value could never be reached anyway within a sane window)
    static constexpr size_t max_hits = 4096;
    FireSmoke(const json& rule, std::shared_ptr<RuleContext> ctx);
    int min_frames;
    double window_s;
    std::vector<double> hit_ts;
    int streak = 0;
    size_t state_size() const override { return Rule::state_size() + hit_ts.size(); }
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
};

}  // namespace aibox
