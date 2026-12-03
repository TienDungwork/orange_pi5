#include "zone.hpp"

#include <algorithm>
#include <cmath>

namespace aibox {

DwellRule::DwellRule(const json& rule, std::shared_ptr<RuleContext> c, const RuleTypeInfo& inf, Params p)
    : Rule(rule, std::move(c), inf), exit_grace_s(p.exit_grace_s), red_while_inside(p.red_while_inside) {
    dwell_s = std::max(0.0, cfg_float(p.dwell_key, p.default_dwell_s));
}

json DwellRule::extra(const Obj&, double dwell) const {
    return dwell_s > 0 ? json{{"dwell_s", py_round(dwell, 1)}} : json::object();
}

json DwellRule::box_facts(const TrackKey& k, long long ts_ms) const {
    const double* t = enter.get(k);
    if (!t || out_since.contains(k)) return nullptr;
    const double dwell = static_cast<double>(ts_ms) / 1000.0 - *t;
    return {{"dwell_s", static_cast<long long>(std::floor(std::max(0.0, dwell)))}};
}

void DwellRule::drop_track_state(const TrackKey& k) {
    enter.erase(k);
    out_since.erase(k);
    first.erase(k);
    done.erase(k);
}

void DwellRule::clear_track_state() {
    enter.clear();
    out_since.clear();
    first.clear();
    done.clear();
}

std::vector<Event> DwellRule::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        if (!first.contains(k)) {  // a new track: an ID switch keeps the dwell (loitering: 60 s through a crowd)
            first.set(k, now);
            auto prev = inherit_track(o, now, present, enter);
            // "already reported" only for the same object (another person stepping out there gets his own event)
            if (prev && done.pop(*prev) && inherited_same_) done.set(k, true);
        }
        if (o.held) continue;  // predicted box: keep state (and colour), never fire
        if (inside(o, now)) {
            enter.setdefault(k, now);
            out_since.erase(k);
        } else if (enter.contains(k)) {
            double since = out_since.setdefault(k, now);
            if (now - since > exit_grace_s) {
                enter.erase(k);
                out_since.erase(k);
                done.erase(k);  // left: the next stay is a new one
            }
        }
        if (!enter.contains(k) || out_since.contains(k)) {
            violating.erase(k);
            continue;
        }
        double dwell = now - enter.at(k);
        if (red_while_inside || dwell >= dwell_s)
            violating.insert(k);
        else
            violating.erase(k);
        if (dwell >= dwell_s && !done.contains(k) && can_fire(k, now)) {
            done.set(k, true);
            events.push_back(make_event(ts_ms, &o, extra(o, dwell)));
        }
    }
    for (auto it = violating.begin(); it != violating.end();) {
        if (!present.count(*it))
            it = violating.erase(it);
        else
            ++it;
    }
    return events;
}

Intrusion::Intrusion(const json& rule, std::shared_ptr<RuleContext> c)
    : DwellRule(rule, std::move(c), *rule_type("intrusion"), Params{"min_duration_s", 1.0, 1.0, true}) {}

Loitering::Loitering(const json& rule, std::shared_ptr<RuleContext> c)
    : DwellRule(rule, std::move(c), *rule_type("loitering"), Params{"dwell_s", 60.0, 5.0, false}) {}

VehicleDetect::VehicleDetect(const json& rule, std::shared_ptr<RuleContext> c)
    : DwellRule(rule, std::move(c), *rule_type("vehicle_detect"), Params{"min_duration_s", 0.0, 1.0, true}) {}

json VehicleDetect::extra(const Obj& o, double) const { return {{"vehicle_class", o.cls}}; }

// ------------------------------------------------------------------ illegal parking
IllegalParking::IllegalParking(const json& rule, std::shared_ptr<RuleContext> c)
    : DwellRule(rule, std::move(c), *rule_type("illegal_parking"), Params{"dwell_s", 300.0, 3.0, false}) {
    max_move = cfg_float("max_move", 0.05);
}

void IllegalParking::drop_track_state(const TrackKey& k) {
    DwellRule::drop_track_state(k);
    anchor.erase(k);
    anchor_t.erase(k);
}

void IllegalParking::clear_track_state() {
    DwellRule::clear_track_state();
    anchor.clear();
    anchor_t.clear();
}

std::vector<Event> IllegalParking::on_track_gone(const TrackKey& key, long long) {
    if (enter.contains(key) && anchor.contains(key)) {
        auto tl = track_last_.find(key);
        spots.push_back({anchor.at(key), enter.at(key),
                         tl == track_last_.end() ? std::nullopt : std::optional<double>(tl->second),
                         seen.get_or(key, 0.0), done.contains(key)});
        // spots are pruned (spot_keep_s) only when a new stationary track appears: bounded here as well
        if (spots.size() > max_spots) spots.erase(spots.begin(), spots.end() - static_cast<long>(max_spots));
    }
    return {};
}

// ((dx) ** 2 + (dy) ** 2) ** 0.5 as in the Python (pow, not sqrt: same last bit)
static double dist(Point a, Point b) {
    return std::pow((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y), 0.5);
}

void IllegalParking::inherit(const Obj& o, Point c, double now) {
    TrackKey ok = o.key();
    auto near = [&](Point a) { return dist(c, a) <= max_move; };
    struct Best {
        double enter;
        std::optional<double> fired;
        bool done;
    };
    std::optional<Best> best;
    for (const auto& [k, a] : anchor) {  // a track still alive (other class) or not yet GC'd
        if (k != ok && enter.contains(k) && near(a) && (!best || enter.at(k) < best->enter)) {
            auto tl = track_last_.find(k);
            best = Best{enter.at(k), tl == track_last_.end() ? std::nullopt : std::optional<double>(tl->second),
                        done.contains(k)};
        }
    }
    std::vector<Spot> keep;
    for (const auto& s : spots)
        if (now - s.last_seen <= spot_keep_s) keep.push_back(s);
    spots = keep;
    for (const auto& s : spots)
        if (near(s.anchor) && (!best || s.enter < best->enter)) best = Best{s.enter, s.fired, s.done};
    if (best) {  // the same parked vehicle re-tracked: its stationary time and "already reported"
        enter.set(ok, best->enter);
        if (best->fired) track_last_[ok] = *best->fired;
        if (best->done) done.set(ok, true);
    }
}

bool IllegalParking::inside(const Obj& o, double now) {
    TrackKey k = o.key();
    if (!in_zone(o)) {
        anchor.erase(k);
        anchor_t.erase(k);
        return false;
    }
    Point c = o.anchor();
    const Point* a = anchor.get(k);
    if (!a) {
        anchor.set(k, c);
        anchor_t.set(k, now);
        out_since.erase(k);
        if (!enter.contains(k)) inherit(o, c, now);  // not already carried over from a lost track (inherit_track)
    } else {
        const double moved = dist(c, *a);
        const bool settling = now - anchor_t.get_or(k, -1e18) <= settle_s;
        if (moved > max_move || (settling && moved > settle_move * max_move)) {
            anchor.set(k, c);
            if (moved > max_move) anchor_t.set(k, now);  // a real move starts a new settling phase
            enter.erase(k);  // moved: restart the stationary timer
            out_since.erase(k);
            if (moved > max_move) done.erase(k);  // parked again elsewhere: a new stationary episode
        }
    }
    return true;
}

std::vector<Event> IllegalParking::gc(double now, long long ts_ms) {
    auto events = DwellRule::gc(now, ts_ms);
    spots.erase(std::remove_if(spots.begin(), spots.end(), [&](const Spot& s) { return now - s.last_seen > spot_keep_s; }),
                spots.end());
    return events;
}

json IllegalParking::extra(const Obj& o, double dwell) const {
    return {{"dwell_s", py_round(dwell, 1)}, {"vehicle_class", o.cls}};
}

}  // namespace aibox
