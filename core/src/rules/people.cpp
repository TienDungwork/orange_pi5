#include "people.hpp"

#include <algorithm>
#include <cmath>

namespace aibox {

// ------------------------------------------------------------------ queue
QueueMonitor::QueueMonitor(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("queue")) {
    max_people = std::max(1, cfg_int("max_people", 5));
    max_wait_s = std::max(0.0, cfg_float("max_wait_s", 300.0));
    sustain_s = std::max(0.0, cfg_float("sustain_s", 30.0));
}

void QueueMonitor::drop_track_state(const TrackKey& k) {
    enter.erase(k);
    out_since.erase(k);
    first.erase(k);
    wait_fired.erase(k);
}

void QueueMonitor::clear_track_state() {
    enter.clear();
    out_since.clear();
    first.clear();
    wait_fired.clear();
}

void QueueMonitor::reset() {
    Rule::reset();
    over_since.reset();
    under_since.reset();
    count = 0;
    longest = 0.0;
}

json QueueMonitor::counter() const {
    json values = {{"count", count}, {"max", max_people}, {"longest_wait_s", static_cast<long long>(longest)}};
    if (auto avg = avg_wait()) values["avg_wait_s"] = py_round_int(*avg);
    return {{"values", values}};
}

void QueueMonitor::finish(const TrackKey& k, double end) {
    auto start = enter.pop(k);
    out_since.erase(k);
    wait_fired.erase(k);
    if (start && end - *start >= min_wait_s) {
        waits.push_back(end - *start);
        if (waits.size() > 50) waits.erase(waits.begin(), waits.end() - 50);
    }
}

std::optional<double> QueueMonitor::avg_wait() const {
    if (waits.empty()) return std::nullopt;
    double s = 0;
    for (double w : waits) s += w;
    return s / static_cast<double>(waits.size());
}

bool QueueMonitor::can_fire_track(const TrackKey& key, double now) const {
    auto it = track_last_.find(key);
    double last = it == track_last_.end() ? -1e18 : it->second;
    return now - last >= track_cooldown_s;
}

std::vector<Event> QueueMonitor::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::vector<Obj> inside;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        if (!first.contains(k)) {  // ID switch in the queue: the person keeps waiting (one wait, not two pieces)
            first.set(k, now);
            if (auto prev = inherit_track(o, now, present, enter)) {
                out_since.erase(k);
                if (wait_fired.pop(*prev) && inherited_same_) wait_fired.set(k, true);
            }
        }
        if (in_zone(o)) {
            enter.setdefault(k, now);
            out_since.erase(k);
            inside.push_back(o);
        } else if (enter.contains(k)) {
            double since = out_since.setdefault(k, now);
            if (now - since > exit_grace_s) finish(k, since);
        }
    }
    count = 0;
    for (const Obj& o : inside)
        if (!o.held) ++count;
    counters->add_sample(id, camera_id, ts_ms, count);
    std::map<TrackKey, double> waits_now;
    longest = 0.0;
    bool any = false;
    for (const Obj& o : inside) {
        double w = now - enter.at(o.key());
        waits_now[o.key()] = w;
    }
    for (const auto& [k, w] : waits_now) {
        longest = any ? std::max(longest, w) : w;
        any = true;
    }
    auto avg = avg_wait();
    json base = {{"count", count}, {"max_people", max_people}};
    if (avg) base["avg_wait_s"] = py_round_int(*avg);
    // too many people, sustained
    if (count > max_people) {
        under_since.reset();
        if (!over_since) over_since = now;
        if (now - *over_since >= sustain_s && can_fire(std::nullopt, now)) {
            json extra = base;
            extra["longest_wait_s"] = py_round_int(longest);
            Event ev = make_event(ts_ms, nullptr, extra,
                                  "Hàng chờ quá dài (" + std::to_string(count) + "/" + std::to_string(max_people) + " người)");
            ev.bbox = union_box(inside);
            ev.label = std::to_string(count) + " người";
            events.push_back(ev);
        }
    } else if (over_since) {  // a missed detection does not restart the sustain timer
        if (!under_since) under_since = now;
        if (now - *under_since >= under_grace_s) {
            over_since.reset();
            under_since.reset();
        }
    }
    // one person waiting too long
    std::set<TrackKey> too_long;
    if (max_wait_s > 0) {
        for (const Obj& o : inside) {
            double w = waits_now[o.key()];
            if (w < max_wait_s) continue;
            too_long.insert(o.key());
            // once per wait (the per-track cooldown alone re-reported a person still waiting after cooldown_s)
            if (o.held || wait_fired.contains(o.key()) || !can_fire_track(o.key(), now)) continue;
            wait_fired.set(o.key(), true);
            auto rule_last = rule_last_;  // a per-person event must not hold back the queue-length one
            json extra = base;
            extra["wait_s"] = py_round_int(w);
            events.push_back(make_event(ts_ms, &o, extra, "Khách chờ quá lâu (" + mmss(w) + ")", mmss(w)));
            rule_last_ = rule_last;
        }
    }
    for (const Obj& o : inside) labels[o.key()] = mmss(waits_now[o.key()]);
    violating = too_long;
    if (over_since)
        for (const Obj& o : inside) violating.insert(o.key());
    texts = {name + ": " + std::to_string(count) + " người · chờ lâu nhất " + mmss(longest) +
             (avg ? " · TB " + mmss(*avg) : std::string())};
    return events;
}

std::vector<Event> QueueMonitor::on_track_gone(const TrackKey& key, long long ts_ms) {
    if (enter.contains(key)) {
        const double* os = out_since.get(key);
        double end = os ? *os : seen.get_or(key, static_cast<double>(ts_ms) / 1000.0);
        finish(key, end);
    }
    return {};
}

// ------------------------------------------------------------------ person down
PersonDown::PersonDown(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("person_down")) {
    lying_ratio = std::max(0.6, cfg_float("lying_ratio", 1.1));
    min_down_s = std::max(1.0, cfg_float("min_down_s", 5.0));
    max_move = cfg_float("max_move", 0.04);
    require_fall = cfg_bool(cfg, "require_fall", true);
    fall_window_s = std::max(1.0, cfg_float("fall_window_s", 10.0));
}

double PersonDown::ratio(const Obj& o) const { return o.h > 0 ? (o.w * frame_aspect) / o.h : 0.0; }

std::vector<Event> PersonDown::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        if (o.held || !in_zone(o)) continue;
        if (!stood.contains(k) && !down.contains(k)) {
            // a fall changes the box shape at once: the tracker often gives the fallen person a new id. Carry the
            // "seen standing" time over from a track lost right there (else require_fall never sees a fall)
            auto prev = predecessor(o, now, present, 2.0, 1.0);
            if (prev && stood.contains(*prev)) stood.set(k, stood.at(*prev));
            // a person already reported lying, re-tracked as he lies (same box): not reported again
            if (prev && fired_down.contains(*prev) && same_object(*prev, o, now)) {
                fired_down.set(k, true);
                if (auto it = track_last_.find(*prev); it != track_last_.end()) track_last_[k] = it->second;
            }
        }
        double r = ratio(o);
        if (r > 0 && 1.0 / r >= stand_ratio) {
            stood.set(k, now);
            down.erase(k);
            fired_down.erase(k);  // up again: a new fall is a new event (after cooldown_s)
            violating.erase(k);
            continue;
        }
        if (r < lying_ratio) {
            down.erase(k);
            continue;
        }
        if (require_fall && now - stood.get_or(k, -1e18) > fall_window_s && !down.contains(k))
            continue;  // lying since we first saw it (or standing too long ago): not a fall
        const auto* start = down.get(k);
        Point c = o.center();
        if (!start || std::pow((c.x - start->second.x) * (c.x - start->second.x) +
                                   (c.y - start->second.y) * (c.y - start->second.y),
                               0.5) > max_move) {
            down.set(k, {now, c});  // first lying frame / still moving: (re)start the timer
            continue;
        }
        double dur = now - start->first;
        if (dur < min_down_s) continue;
        violating.insert(k);
        labels[k] = "Nằm " + std::to_string(static_cast<long long>(dur)) + " s";
        if (!fired_down.contains(k) && can_fire(k, now)) {  // once while down (not again every track_cooldown_s)
            fired_down.set(k, true);
            bool fell = now - stood.get_or(k, -1e18) <= fall_window_s + dur;
            std::string t = fell ? "Phát hiện người ngã" : "Người nằm bất động";
            Event ev = make_event(ts_ms, &o, {{"down_s", py_round(dur, 1)}, {"fall", fell}, {"ratio", py_round(r, 2)}}, t);
            events.push_back(urgent(ev));
        }
    }
    for (auto it = violating.begin(); it != violating.end();) {
        if (!down.contains(*it))
            it = violating.erase(it);
        else
            ++it;
    }
    return events;
}

// ------------------------------------------------------------------ tailgating
Tailgating::Tailgating(const json& rule, std::shared_ptr<RuleContext> c)
    : FaceVoting(rule, std::move(c), *rule_type("tailgating")), crosser(std::nullopt, json::object()) {
    line = line_or_none(get_or_null(cfg, "line"));
    json d = get_or_null(cfg, "direction");
    direction = py_truthy(d) ? py_str(d) : "a_to_b";
    if (direction != "a_to_b" && direction != "b_to_a" && direction != "both") direction = "a_to_b";
    window_s = std::max(0.5, cfg_float("window_s", 3.0));
    decide_wait_s = std::max(0.0, cfg_float("decide_wait_s", 5.0));
    crosser = LineCrosser(line, cfg);
}

void Tailgating::drop_named(const std::string& n, const TrackKey* k) {
    if (n == "flash") {
        if (k)
            flash.erase(*k);
        else
            flash.clear();
        return;
    }
    FaceVoting::drop_named(n, k);
}

bool Tailgating::active(long long ts_ms) const { return line.has_value() && FaceVoting::active(ts_ms); }

void Tailgating::reset() {
    FaceVoting::reset();
    groups.clear();
    ids.clear();
    crosser.forget({});
}

bool Tailgating::in_groups(const TrackKey& k) const {
    for (const auto& g : groups)
        for (const auto& m : g.members)
            if (m.key == k) return true;
    return false;
}

std::vector<Event> Tailgating::gc(double now, long long ts_ms) {
    for (const auto& [k, d] : decided)  // keep identities of people in open passages before their state goes
        if (in_groups(k)) ids[k] = d;
    auto events = FaceVoting::gc(now, ts_ms);
    crosser.forget(seen_keys(seen));
    return events;
}

std::vector<Event> Tailgating::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    auto passed = [&](const Obj& o, const std::string& d) {
        if (d.empty() || (direction != "both" && d != direction)) return;
        flash.set(o.key(), now);
        Group* g = (!groups.empty() && now - groups.back().start <= window_s) ? &groups.back() : nullptr;
        if (!g) {
            groups.push_back(Group{now, {}});
            g = &groups.back();
        }
        bool have = false;
        for (const auto& m : g->members) have = have || m.key == o.key();
        if (!have) g->members.push_back({o.key(), ts_ms, o});
    };
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        inherit_crossing(*this, crosser, o, now, present);
        passed(o, crosser.update(o, now));
    }
    for (const auto& [k, d] : crosser.flush_lost(present, now)) {
        auto bi = boxes.find(k);
        if (bi != boxes.end()) passed(bi->second, d);
    }
    std::vector<Group> done;
    for (auto it = groups.begin(); it != groups.end();) {
        if (now - it->start >= window_s + decide_wait_s) {
            done.push_back(*it);
            it = groups.erase(it);
        } else {
            ++it;
        }
    }
    for (const auto& g : done) {
        auto e = judge(g, ts_ms, now);
        events.insert(events.end(), e.begin(), e.end());
    }
    for (auto it = ids.begin(); it != ids.end();) {
        if (!in_groups(it->first))
            it = ids.erase(it);
        else
            ++it;
    }
    violating.clear();
    for (const auto& [k, t] : flash)
        if (now - t <= flash_s && suspect(k)) violating.insert(k);
    return events;
}

const json* Tailgating::identity(const TrackKey& k) const {
    auto it = decided.find(k);
    if (it != decided.end() && py_truthy(it->second)) return &it->second;
    auto i2 = ids.find(k);
    if (i2 != ids.end() && py_truthy(i2->second)) return &i2->second;  // `decided.get(k) or ids.get(k)`
    return nullptr;
}

bool Tailgating::suspect(const TrackKey& k) const {
    const json* d = identity(k);
    return !d || py_str(get_or_null(*d, "status")) != "known" || is_blacklist(d);
}

std::vector<Event> Tailgating::judge(const Group& g, long long ts_ms, double) {
    struct M {
        TrackKey k;
        const Obj* o;
        const json* d;
    };
    std::vector<M> known, others, black;
    // followers cross at / after the first recognised person (members are in crossing order); someone passing before
    // him is not following him (2026-11-20: a stranger 1 s ahead of an employee was reported as tailgating)
    std::optional<long long> first_known;
    bool any_black = false;
    for (const auto& m : g.members) {
        const json* d = identity(m.key);
        if (!d || py_str(get_or_null(*d, "status")) != "known") continue;
        if (is_blacklist(d))
            any_black = true;
        else if (!first_known || m.ts < *first_known)
            first_known = m.ts;
    }
    for (const auto& m : g.members) {
        const json* d = identity(m.key);
        if (d && py_str(get_or_null(*d, "status")) == "known")
            (is_blacklist(d) ? black : known).push_back({m.key, &m.obj, d});
        else if (!any_black && first_known && m.ts < *first_known)
            continue;  // ahead of the employee: not a follower (a blacklisted person still makes it an event)
        else
            others.push_back({m.key, &m.obj, d});
    }
    std::vector<M> followers;
    if (!black.empty()) {
        followers = black;
        followers.insert(followers.end(), others.begin(), others.end());
    } else if (!known.empty() && !others.empty()) {
        followers = others;
    } else {
        return {};
    }
    json names = json::array();
    for (const auto& m : known) {
        json n = get_or_null(*m.d, "name");
        if (py_truthy(n)) names.push_back(n);
    }
    int n_str = 0;
    for (const auto& m : others)
        if (m.d && py_str(get_or_null(*m.d, "status")) == "stranger") ++n_str;
    std::string t;
    if (!black.empty()) {
        t = "Danh sách đen đi qua cửa";
    } else {
        std::string joined;
        for (size_t i = 0; i < names.size() && i < 3; ++i) joined += (i ? ", " : "") + py_str(names[i]);
        t = "Đi theo đuôi: " + std::to_string(others.size()) + " người không nhận diện đi cùng " + joined;
    }
    json extra = {{"passage_count", g.members.size()}, {"known_count", known.size()},
                  {"unrecognised_count", others.size()}, {"stranger_count", n_str},
                  {"known_names", names}, {"window_s", window_s}};
    Event ev = make_event(ts_ms, followers[0].o, extra, t);
    std::vector<Obj> box_objs;
    for (const auto& m : followers) box_objs.push_back(*m.o);
    for (const auto& m : known) box_objs.push_back(*m.o);
    ev.bbox = union_box(box_objs);
    json sev = get_or_null(cfg, "severity");
    ev.severity = !black.empty() ? "critical" : (py_truthy(sev) ? py_str(sev) : "warning");
    ev.crop = true;
    // E1: the event image / face_crop media is the engine's head crop of the first follower's face (the snapshot
    // comes up to window_s + decide_wait_s after the passage, when the people are usually gone)
    attach_shot(ev, followers[0].k, followers[0].d);
    return {ev};
}

json Tailgating::shapes() const {
    if (!line) return json::array();
    return json::array({{{"points", points_json({line->first, line->second})},
                         {"label", name},
                         {"color", violating.empty() ? ZONE_COLOR : ALERT_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

}  // namespace aibox
