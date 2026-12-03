// Zone-dwell rules (port of runner/aibox_runner/rules/zone.py): intrusion, loitering, vehicle_detect, illegal_parking.
#pragma once

#include <memory>
#include <tuple>
#include <vector>

#include "base.hpp"

namespace aibox {

// A track whose anchor stays inside the polygon for `dwell` seconds fires once per stay (`done`, cleared when it leaves
// for longer than exit_grace_s; a new stay fires again once cooldown_s has passed since its last event). Brief exits
// (< exit_grace_s) do not reset the timer. Held (predicted) boxes keep the state but never fire.
class DwellRule : public Rule {
public:
    struct Params {
        const char* dwell_key = "min_duration_s";
        double default_dwell_s = 0.0;
        double exit_grace_s = 1.0;
        bool red_while_inside = true;  // display: red as soon as inside (else only after the dwell)
    };
    DwellRule(const json& rule, std::shared_ptr<RuleContext> ctx, const RuleTypeInfo& info, Params p);

    double dwell_s, exit_grace_s;
    bool red_while_inside;
    OrderedDict<TrackKey, double> enter, out_since, first;
    OrderedDict<TrackKey, bool> done;  // fired during the current stay
    size_t state_size() const override {
        return Rule::state_size() + enter.size() + out_since.size() + first.size() + done.size();
    }

    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    // {"dwell_s": whole seconds inside the zone} while the track is inside (not during a brief exit)
    json box_facts(const TrackKey& k, long long ts_ms) const override;

protected:
    virtual bool inside(const Obj& o, double now) { return in_zone(o); }
    virtual json extra(const Obj& o, double dwell) const;
    void drop_track_state(const TrackKey& k) override;
    void clear_track_state() override;
};

class Intrusion : public DwellRule {
public:
    Intrusion(const json& rule, std::shared_ptr<RuleContext> ctx);
};

class Loitering : public DwellRule {
public:
    Loitering(const json& rule, std::shared_ptr<RuleContext> ctx);
};

class VehicleDetect : public DwellRule {
public:
    VehicleDetect(const json& rule, std::shared_ptr<RuleContext> ctx);

protected:
    json extra(const Obj& o, double dwell) const override;
};

// Vehicle stationary inside the zone for dwell_s; moving more than max_move restarts the timer. A new track appearing
// where a stationary vehicle was (any vehicle class, lost < spot_keep_s ago, or still there) carries over its
// stationary time and its "already reported".
class IllegalParking : public DwellRule {
public:
    static constexpr double spot_keep_s = 60.0;
    static constexpr size_t max_spots = 256;  // bound (C3): the oldest spot goes first (Python: unbounded list)
    IllegalParking(const json& rule, std::shared_ptr<RuleContext> ctx);
    double max_move;
    OrderedDict<TrackKey, Point> anchor;
    OrderedDict<TrackKey, double> anchor_t;  // when the anchor was (re)set: the settling phase follows a tighter radius
    struct Spot {
        Point anchor;
        double enter;
        std::optional<double> fired;
        double last_seen;
        bool done = false;  // the stationary vehicle was reported
    };
    std::vector<Spot> spots;  // stationary vehicles whose track ended (pruned after spot_keep_s when a track starts)
    // after an anchor reset the vehicle is still settling (braking, the box catching up) for settle_s: movements over
    // settle_move x max_move restart the timer then (it fired ~0.5 s early: the last approach within max_move counted
    // as standing still)
    static constexpr double settle_s = 2.0, settle_move = 0.25;
    size_t state_size() const override {
        return DwellRule::state_size() + anchor.size() + anchor_t.size() + spots.size();
    }
    std::vector<Event> on_track_gone(const TrackKey& key, long long ts_ms) override;

protected:
    bool inside(const Obj& o, double now) override;
    json extra(const Obj& o, double dwell) const override;
    void drop_track_state(const TrackKey& k) override;
    void clear_track_state() override;
    // also forgets spots older than spot_keep_s (Python prunes them only when a new track starts; a pruned spot is
    // never used either way)
    std::vector<Event> gc(double now, long long ts_ms) override;

private:
    void inherit(const Obj& o, Point c, double now);
};

}  // namespace aibox
