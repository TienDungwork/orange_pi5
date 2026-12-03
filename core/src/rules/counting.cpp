#include "counting.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace aibox {

bool cfg_bool(const json& cfg, const char* key, bool def) {
    const json* v = get(cfg, key);
    return v ? py_truthy(*v) : def;
}

static double cfg_num(const json& cfg, const char* key, double def) {  // float(cfg.get(key, def))
    const json* v = get(cfg, key);
    if (!v) return def;
    return py_float(*v).value_or(def);
}

std::optional<BBox> union_box(const std::vector<Obj>& objs) {
    if (objs.empty()) return std::nullopt;
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    for (const Obj& o : objs) {
        x0 = std::min(x0, o.x);
        y0 = std::min(y0, o.y);
        x1 = std::max(x1, o.x + o.w);
        y1 = std::max(y1, o.y + o.h);
    }
    x0 = std::max(0.0, x0);
    y0 = std::max(0.0, y0);
    x1 = std::min(1.0, x1);
    y1 = std::min(1.0, y1);
    return BBox{x0, y0, std::max(0.0, x1 - x0), std::max(0.0, y1 - y0)};
}

std::string mmss(double s) {
    long long v = static_cast<long long>(std::max(0.0, s));
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02lld:%02lld", v / 60, v % 60);
    return buf;
}

json line_counter(CounterStore& counters, const json& rule_id, long long ts_ms) {
    auto [n_in, n_out] = ts_ms ? counters.today(rule_id, ts_ms) : std::make_pair(0LL, 0LL);
    json classes = json::object();
    if (ts_ms)
        for (const auto& [cls, n] : counters.today_classes(rule_id, ts_ms)) classes[cls] = {{"in", n.first}, {"out", n.second}};
    return {{"values", {{"in", n_in}, {"out", n_out}}}, {"classes", classes}};
}

std::set<TrackKey> seen_keys(const OrderedDict<TrackKey, double>& seen) {
    std::set<TrackKey> out;
    for (const auto& kv : seen) out.insert(kv.first);
    return out;
}

// ------------------------------------------------------------------ crowd
CrowdCount::CrowdCount(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("crowd_count")) {
    max_count = cfg_int("max_count", 10);
    json ss = get_or_null(cfg, "sustain_s");
    bool has = !ss.is_null() && !(ss.is_string() && ss.get_ref<const std::string&>().empty());
    min_duration_s = std::max(0.0, cfg_float(has ? "sustain_s" : "min_duration_s", 0.0));
}

void CrowdCount::reset() {
    Rule::reset();
    count = 0;
    over_since.reset();
    under_since.reset();
}

std::vector<Event> CrowdCount::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Obj> inside;
    for (const Obj& o : objs)
        if (in_zone(o)) inside.push_back(o);
    // held boxes are not real detections: during an ID switch the held old box and the new track would both count
    count = 0;
    for (const Obj& o : inside)
        if (!o.held) ++count;
    counters->add_sample(id, camera_id, ts_ms, count);
    texts = {name + " · Trong vùng: " + std::to_string(count) + "/" + std::to_string(max_count)};
    if (count <= max_count) {
        violating.clear();
        if (over_since) {
            if (!under_since) under_since = now;
            if (now - *under_since >= under_grace_s) {
                over_since.reset();
                under_since.reset();
            }
        }
        return {};
    }
    under_since.reset();
    violating.clear();
    for (const Obj& o : inside) violating.insert(o.key());
    if (!over_since) over_since = now;
    if (now - *over_since < min_duration_s || !can_fire(std::nullopt, now)) return {};
    std::vector<Obj> real;
    for (const Obj& o : inside)
        if (!o.held) real.push_back(o);
    const std::vector<Obj>& pool = real.empty() ? inside : real;
    // max_count < 0 (a config of -1): "over" with nobody inside; Python's max() of nothing raises (the frame is
    // dropped) - no event here either, never an empty-vector index
    if (pool.empty()) return {};
    const Obj* best = &pool[0];
    for (const Obj& o : pool)
        if (o.conf > best->conf) best = &o;
    json extra = {{"count", count}, {"max_count", max_count}};
    if (min_duration_s > 0) extra["sustain_s"] = py_round(now - *over_since, 1);
    Event ev = make_event(ts_ms, nullptr, extra);
    ev.conf = py_round(best->conf, 4);
    ev.cls = best->cls;
    ev.bbox = union_box(inside);
    ev.label = std::to_string(count) + " người";
    std::string t = min_duration_s > 0 ? "Tụ tập đông người" : title;
    ev.title = t + " (" + std::to_string(count) + "/" + std::to_string(max_count) + ")";
    return {ev};
}

// ------------------------------------------------------------------ line crosser
LineCrosser::LineCrosser(std::optional<Line> l, const json& cfg) : line(std::move(l)) {
    margin = cfg_num(cfg, "hysteresis", 0.015);
    trigger = std::min(margin, cfg_num(cfg, "trigger_margin", 0.006));
    const json* sf = get(cfg, "settle_frames");
    settle = std::max(1, static_cast<int>(sf ? py_int(*sf).value_or(2) : 2));
    // (the old rebounce_s config key is ignored: crossings alternate, a bounce back is a crossing back)
    confirm_s = std::max(0.0, cfg_num(cfg, "confirm_s", 1.0));
    lost_s = std::max(0.0, cfg_num(cfg, "cross_lost_s", 0.5));
    Line ln = line ? *line : Line{{0.0, 0.0}, {1.0, 0.0}};
    double dx = ln.second.x - ln.first.x, dy = ln.second.y - ln.first.y;
    len_ = std::max(1e-6, std::pow(dx * dx + dy * dy, 0.5));
}

std::string LineCrosser::update(const Obj& o, double now) {
    if (!line || o.held) return "";
    TrackKey k = o.key();
    Point p = o.anchor();
    double dist = side(*line, p) / len_;  // signed distance from the line, frame units
    bool right = dist > 0;
    double ad = std::fabs(dist);
    const Side* s = armed.get(k);
    if (!s) {
        pending.erase(k);
        if (ad >= trigger) armed.set(k, {right, p});  // a new track: the side it shows up on (even inside the band)
        return "";
    }
    if (s->right == right) {  // on its side: no crossing under way
        pending.erase(k);
        if (ad >= trigger) armed.set(k, {right, p});
        return "";
    }
    Pending* pd = pending.get(k);
    if (ad < trigger) {
        // just over the line (within trigger_margin): a crossing under way stays pending (a person stopping right
        // past the line, the box wobbling a few px) - completed after confirm_s or when the track is lost there
        if (!pd) return "";
        pd->last_t = now;
        pd->p = p;
        if (pd->n >= settle && now - pd->since >= confirm_s) return confirm(k, right, p, now);
        return "";
    }
    if (!pd) pd = &pending.set(k, Pending{0, now, now, p});
    pd->n += 1;
    pd->last_t = now;
    pd->p = p;
    if (pd->n < settle) return "";
    // settled over the line: a crossing once clearly over, or still over after confirm_s (stopped just past it);
    // swaying within the hysteresis band never completes one
    if (ad < margin && now - pd->since < confirm_s) return "";
    return confirm(k, right, p, now);
}

std::string LineCrosser::confirm(const TrackKey& k, bool right, Point p, double now) {
    const Side* s = armed.get(k);
    Point from = s ? s->p : p;
    armed.set(k, {right, p});
    pending.erase(k);
    std::string d = crossed(*line, from, p);
    if (d.empty()) return "";  // changed side outside the segment's extent (the side still changes)
    crossed_at.set(k, now);
    last_dir.set(k, d);
    return d;
}

std::vector<std::pair<TrackKey, std::string>> LineCrosser::flush_lost(const std::set<TrackKey>& present, double now) {
    std::vector<std::pair<TrackKey, std::string>> out;
    if (!line) return out;
    std::vector<TrackKey> due;
    for (const auto& [k, pd] : pending)
        if (!present.count(k) && pd.n >= settle && now - pd.last_t >= lost_s && armed.contains(k)) due.push_back(k);
    for (const auto& k : due) {
        Pending pd = pending.at(k);
        std::string d = confirm(k, !armed.at(k).right, pd.p, now);
        if (!d.empty()) out.emplace_back(k, d);
    }
    return out;
}

void LineCrosser::inherit(const TrackKey& from, const TrackKey& to) {
    if (from == to) return;
    if (auto v = armed.pop(from)) armed.set(to, *v);
    if (auto v = pending.pop(from)) pending.set(to, *v);
    if (auto v = crossed_at.pop(from)) crossed_at.set(to, *v);
    if (auto v = last_dir.pop(from)) last_dir.set(to, *v);
}

void inherit_crossing(Rule& r, LineCrosser& crosser, const Obj& o, double now, const std::set<TrackKey>& present) {
    if (o.held || crosser.knows(o.key())) return;
    auto prev = r.predecessor(o, now, present);
    // only a clear continuation (same box, right there): in a crowd another person stepping out where one was lost
    // would take over his side and "cross" (MOT20 GT: 2 false crossings per line at the looser predecessor match)
    if (prev && crosser.knows(*prev) && r.same_object(*prev, o, now)) crosser.inherit(*prev, o.key());
}

void LineCrosser::forget(const std::set<TrackKey>& live) {
    armed.erase_if([&](const TrackKey& k, const auto&) { return !live.count(k); });
    pending.erase_if([&](const TrackKey& k, const auto&) { return !live.count(k); });
    crossed_at.erase_if([&](const TrackKey& k, const auto&) { return !live.count(k); });
    last_dir.erase_if([&](const TrackKey& k, const auto&) { return !live.count(k); });
}

json LineCrosser::facts(const TrackKey& k) const {
    const std::string* d = last_dir.get(k);
    if (!d) return nullptr;
    return {{"dir", *d}};
}

// ------------------------------------------------------------------ line cross
static std::string direction_of(const json& cfg, const char* key, const std::string& def,
                                const std::vector<std::string>& allowed) {
    json v = get_or_null(cfg, key);
    std::string d = py_truthy(v) ? py_str(v) : def;
    return std::find(allowed.begin(), allowed.end(), d) != allowed.end() ? d : def;
}

LineCross::LineCross(const json& rule, std::shared_ptr<RuleContext> c)
    : Rule(rule, std::move(c), *rule_type("line_cross")), crosser(std::nullopt, json::object()) {
    line = line_or_none(get_or_null(cfg, "line"));
    direction = direction_of(cfg, "direction", "both", {"both", "a_to_b", "b_to_a"});
    wrong_way = cfg_bool(cfg, "wrong_way", false) && direction != "both";
    create_events = cfg_bool(cfg, "create_events", false);
    counts = {{"a_to_b", 0}, {"b_to_a", 0}};
    crosser = LineCrosser(line, cfg);
}

std::vector<Event> LineCross::gc(double now, long long ts_ms) {
    auto events = Rule::gc(now, ts_ms);
    crosser.forget(seen_keys(seen));
    return events;
}

void LineCross::reset() {
    Rule::reset();
    crosser.forget({});
}

std::vector<Event> LineCross::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    if (!line) return events;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        inherit_crossing(*this, crosser, o, now, present);  // ID switch at the line: the new track keeps its side
        std::string d = crosser.update(o, now);
        if (!d.empty()) on_cross(o, d, ts_ms, now, events);
    }
    // tracks lost just past the line (walked out of view / occluded there): their crossing completes now
    for (const auto& [k, d] : crosser.flush_lost(present, now)) {
        auto bi = boxes.find(k);
        if (bi != boxes.end()) on_cross(bi->second, d, ts_ms, now, events);
    }
    violating.clear();
    for (const auto& [k, t] : flash)
        if (now - t <= flash_s) violating.insert(k);
    last_ts = ts_ms;
    auto [n_in, n_out] = counters->today(id, ts_ms);  // today since local midnight (in = A->B)
    texts = {name + ": Vào " + std::to_string(n_in) + " · Ra " + std::to_string(n_out)};
    return events;
}

void LineCross::on_cross(const Obj& o, const std::string& d, long long ts_ms, double now, std::vector<Event>& events) {
    TrackKey k = o.key();
    counts[d] += 1;
    auto& cc = class_counts[o.cls];
    if (cc.empty()) cc = {{"a_to_b", 0}, {"b_to_a", 0}};
    cc[d] += 1;
    counters->add_cross(id, camera_id, ts_ms, d, o.cls);  // reports: every crossing, no cooldown
    if (wrong_way) {
        if (d == direction) return;  // allowed direction: counted only
    } else if (direction != "both" && d != direction) {
        return;
    }
    flash.set(k, now);  // the LiveView flash of a crossing (also when counting only)
    if (!wrong_way && !create_events) return;  // count only: no event per crossing
    // per track: an event per crossing, spaced by cooldown_s (track_cooldown_s); the counts above are never held back
    if (!can_fire(k, now)) return;
    json extra = {{"direction", d}, {"count_a_to_b", counts["a_to_b"]}, {"count_b_to_a", counts["b_to_a"]},
                  {"object_class", o.cls}};
    if (wrong_way) {
        extra["wrong_way"] = true;
        extra["allowed_direction"] = direction;
        Event ev = make_event(ts_ms, &o, extra, std::string("Đi ngược chiều"));
        json sev = get_or_null(cfg, "severity");
        ev.severity = py_truthy(sev) ? py_str(sev) : "warning";
        events.push_back(ev);
    } else {
        events.push_back(make_event(ts_ms, &o, extra));
    }
}

json LineCross::shapes() const {
    if (!line) return json::array();
    std::pair<long long, long long> n = last_ts ? counters->today(id, last_ts) : std::make_pair(0LL, 0LL);
    return json::array({{{"points", points_json({line->first, line->second})},
                         {"label", name + " · Vào " + std::to_string(n.first) + " · Ra " + std::to_string(n.second)},
                         {"color", violating.empty() ? ZONE_COLOR : ALERT_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

json LineCross::counter() const { return line ? line_counter(*counters, id, last_ts) : json(nullptr); }

// ------------------------------------------------------------------ staff absent
StaffAbsent::StaffAbsent(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("staff_absent")) {
    min_people = std::max(1, cfg_int("min_people", 1));
    absent_s = std::max(1.0, cfg_float("absent_s", 300.0));
    present_s = std::max(0.0, cfg_float("present_s", 5.0));
    report_return = cfg_bool(cfg, "report_return", true);
}

void StaffAbsent::reset() {
    Rule::reset();
    count = 0;
    absent_since.reset();
    present_since.reset();
    absent_for = 0.0;
    alerted = false;
}

std::vector<Event> StaffAbsent::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::vector<Obj> inside;
    for (const Obj& o : objs)
        if (in_zone(o)) inside.push_back(o);
    count = static_cast<int>(inside.size());
    if (count >= min_people) {
        if (!present_since) present_since = now;
        if (absent_since && now - *present_since >= present_s) {
            double absent = *present_since - *absent_since;
            if (alerted && report_return) {
                Event ev = make_event(ts_ms, nullptr,
                                      {{"status", "returned"}, {"absent_s", py_round(absent, 1)}, {"min_people", min_people},
                                       {"count", count}},
                                      std::string("Đã có người trở lại vị trí"), std::nullopt, false);
                ev.severity = "info";
                std::vector<Obj> real;
                for (const Obj& o : inside)
                    if (!o.held) real.push_back(o);
                ev.bbox = union_box(real.empty() ? inside : real);
                events.push_back(ev);
            }
            absent_since.reset();
            alerted = false;
        }
    } else {
        present_since.reset();
        if (!absent_since) absent_since = now;
        if (!alerted && now - *absent_since >= absent_s) {
            alerted = true;
            events.push_back(make_event(ts_ms, nullptr,
                                        {{"status", "absent"}, {"absent_s", py_round(now - *absent_since, 1)},
                                         {"min_people", min_people}, {"count", count}}));
        }
    }
    absent_for = absent_since && !present_since ? now - *absent_since : 0.0;
    if (absent_since && !present_since) {
        long long gone = static_cast<long long>(now - *absent_since);
        char buf[48];
        std::snprintf(buf, sizeof buf, "%02lld:%02lld", gone / 60, gone % 60);
        texts = {name + ": Vắng " + buf + " (" + std::to_string(count) + "/" + std::to_string(min_people) + ")"};
    } else {
        texts = {name + ": Có mặt " + std::to_string(count) + "/" + std::to_string(min_people)};
    }
    return events;
}

json StaffAbsent::shapes() const {
    if (!polygon) return json::array();
    return json::array({{{"points", points_json(*polygon)},
                         {"label", name},
                         {"color", alerted ? ALERT_COLOR : ZONE_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

json StaffAbsent::counter() const {
    json values = {{"present", count}, {"min_people", min_people}};
    if (absent_for > 0) values["absent_s"] = static_cast<long long>(absent_for);
    return {{"values", values}};
}

// ------------------------------------------------------------------ fire / smoke
FireSmoke::FireSmoke(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("fire_smoke")) {
    min_frames = std::min(static_cast<int>(max_hits), std::max(1, cfg_int("min_frames", 3)));
    window_s = std::max(1.0, cfg_float("window_s", 5.0));
    if (!std::isfinite(window_s)) window_s = 1e9;  // "inf" / "nan": every hit stays (bounded by max_hits)
}

void FireSmoke::reset() {
    Rule::reset();
    hit_ts.clear();
    streak = 0;
}

std::vector<Event> FireSmoke::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<const Obj*> hits;
    for (const Obj& o : objs)
        if (!o.held && o.conf >= confidence && in_zone(o)) hits.push_back(&o);
    std::vector<double> keep;
    for (double t : hit_ts)
        if (now - t <= window_s) keep.push_back(t);
    hit_ts = keep;
    if (!hits.empty()) hit_ts.push_back(now);
    if (hit_ts.size() > max_hits) hit_ts.erase(hit_ts.begin(), hit_ts.end() - static_cast<long>(max_hits));
    streak = static_cast<int>(hit_ts.size());
    violating.clear();
    if (!hit_ts.empty())
        for (const Obj& o : objs)
            if (in_zone(o)) violating.insert(o.key());
    if (hits.empty() || streak < min_frames || !can_fire(std::nullopt, now)) return {};
    const Obj* best = hits[0];
    for (const Obj* o : hits) {
        bool f = o->cls == "fire", bf = best->cls == "fire";
        if (f > bf || (f == bf && o->conf > best->conf)) best = o;
    }
    std::set<std::string> kinds;
    for (const Obj* o : hits) kinds.insert(o->cls);
    std::string t = kinds.count("fire") ? "Phát hiện cháy" : "Phát hiện khói";
    json extra = {{"kinds", kinds}, {"frames", streak}, {"count", hits.size()}, {"window_s", window_s}};
    return {make_event(ts_ms, best, extra, t)};
}

}  // namespace aibox
