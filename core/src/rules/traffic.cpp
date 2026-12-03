#include "traffic.hpp"

#include "camera_rules.hpp"  // class_label

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace aibox {

static const char* LOGN = "aibox.rules";

std::string hms(double s) {
    long long v = static_cast<long long>(std::max(0.0, s));
    char buf[48];
    if (v >= 3600)
        std::snprintf(buf, sizeof buf, "%lld:%02lld:%02lld", v / 3600, v % 3600 / 60, v % 60);
    else
        std::snprintf(buf, sizeof buf, "%02lld:%02lld", v / 60, v % 60);
    return buf;
}

static std::string fmt0(double v) {  // f"{v:.0f}"
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.0f", v);
    return buf;
}

// ------------------------------------------------------------------ vehicle access
VehicleAccess::VehicleAccess(const json& rule, std::shared_ptr<RuleContext> c)
    : PlateRecognition(rule, std::move(c), *rule_type("vehicle_access")), crosser(std::nullopt, json::object()) {
    takes_shots = false;  // no best-read shots: one shot at the crossing instead
    json a = get_or_null(cfg, "alert_on");
    alert_on = py_truthy(a) ? py_str(a) : "all";
    line = line_or_none(get_or_null(cfg, "line"));
    json d = get_or_null(cfg, "in_direction");
    in_dir = py_truthy(d) ? py_str(d) : "a_to_b";
    if (in_dir != "a_to_b" && in_dir != "b_to_a") in_dir = "a_to_b";
    max_stay_s = std::max(0.0, cfg_float("max_stay_h", 0.0)) * 3600.0;
    crosser = LineCrosser(line, cfg);
}

bool VehicleAccess::active(long long ts_ms) const { return line.has_value() && PlateRecognition::active(ts_ms); }

void VehicleAccess::drop_vehicles(const std::set<TrackKey>* live) {
    PlateRecognition::drop_vehicles(live);
    if (!live) {
        passes.clear();
        crossed.clear();
        return;
    }
    passes.erase_if([&](const TrackKey& r, const auto&) { return !live->count(r); });
    crossed.erase_if([&](const TrackKey& r, const auto&) { return !live->count(r); });
}

std::string VehicleAccess::state_path() const {
    if (!counters || counters->spool.empty()) return "";
    // safe_name: a rule id is an int from the API; anything else must not reach outside the spool (C3)
    return counters->spool + "/vehicle_access_" + safe_name(py_str(id)) + ".json";
}

void VehicleAccess::load() {
    if (inside) return;
    inside.emplace();
    std::string p = state_path();
    std::string text;
    if (p.empty() || !read_file(p, text)) return;
    // ordered_json keeps the file's key order (Python dict order) for the plates inside
    auto raw = nlohmann::ordered_json::parse(text, nullptr, false);
    if (raw.is_discarded() || !raw.is_object()) {
        LOGW(LOGN, "rule %s: unreadable %s (starting empty)", py_str(id).c_str(), p.c_str());
        return;
    }
    auto it = raw.find("inside");
    if (it == raw.end() || !it->is_object()) return;
    for (auto e = it->begin(); e != it->end(); ++e)
        if (e.value().is_object()) inside->set(e.key(), json::parse(e.value().dump()));
    while (inside->size() > max_inside) inside->erase(inside->begin());
}

void VehicleAccess::save() {
    std::string p = state_path();
    if (p.empty()) return;
    nlohmann::ordered_json in = nlohmann::ordered_json::object();
    if (inside)
        for (const auto& [plate, entry] : *inside) in[plate] = nlohmann::ordered_json::parse(entry.dump());
    nlohmann::ordered_json doc = {{"inside", in}};
    std::string fname = "vehicle_access_" + safe_name(py_str(id)) + ".json";
    if (!write_file_atomic(counters->spool, fname, doc.dump(-1, ' ', false, json::error_handler_t::replace)))
        LOGW(LOGN, "rule %s: cannot write %s", py_str(id).c_str(), p.c_str());
}

std::vector<Event> VehicleAccess::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    load();
    link_tracks(now, objs);
    std::vector<Event> events;
    last_ts = ts_ms;
    auto passed = [&](const Obj& o, const std::string& d) {
        TrackKey r = root(o.key());
        const auto* last = crossed.get(r);
        if (!(last && last->first == d && now - last->second < same_cross_s)) {  // else: its other track
            crossed.set(r, {d, now});
            counters->add_cross(id, camera_id, ts_ms, d == in_dir ? "a_to_b" : "b_to_a", o.cls);
            const auto* pend = passes.get(r);
            if (pend && pend->first != d) {
                // crossed back before its first pass was reported (nosed over the line and backed out): neither
                // pass is an entry / exit of the lot - no event, nothing kept "inside" (the counters keep both)
                passes.erase(r);
                if (auto sh = shots.pop(r); sh && !sh->empty()) shot_discard.push_back(*sh);
            } else {
                passes.set(r, {d, ts_ms});
                shot_wanted.push_back(r);  // the event image: this moment, not when the plate is decided
            }
        }
        flash.set(o.key(), now);
    };
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey r = root(o.key());
        if (!o.held && in_zone(o)) was_in_zone.set(r, true);
        inherit_crossing(*this, crosser, o, now, present);  // ID switch at the line: the new track keeps its side
        std::string d = crosser.update(o, now);
        if (!d.empty()) passed(o, d);
        if (passes.contains(r)) {
            auto e = maybe_fire(r, ts_ms, now);
            events.insert(events.end(), e.begin(), e.end());
        }
    }
    for (const auto& [k, d] : crosser.flush_lost(present, now)) {  // lost just past the line
        auto bi = boxes.find(k);
        if (bi != boxes.end()) passed(bi->second, d);
    }
    auto lost = decide_lost(ts_ms, now);  // crossed, plate undecided, vehicle lost: decide now
    events.insert(events.end(), lost.begin(), lost.end());
    std::vector<TrackKey> unread;
    for (const auto& [r, p] : passes)
        if (!best_read.contains(r)) unread.push_back(r);
    for (const auto& r : unread) {  // crossed without any read, lost
        if (!passes.contains(r)) continue;
        if (now - last_seen_of(r) >= lost_s) {
            auto e = maybe_fire(r, ts_ms, now, true);
            events.insert(events.end(), e.begin(), e.end());
        }
    }
    violating.clear();
    for (const auto& [k, t] : flash)
        if (now - t <= flash_s) violating.insert(k);
    if (max_stay_s > 0 && now - last_stay_check >= 10) {
        last_stay_check = now;
        auto e = overstays(ts_ms);
        events.insert(events.end(), e.begin(), e.end());
    }
    auto [n_in, n_out] = counters->today(id, ts_ms);
    texts = {name + ": Vào " + std::to_string(n_in) + " · Ra " + std::to_string(n_out) + " · Trong bãi " +
             std::to_string(inside ? inside->size() : 0)};
    return events;
}

std::vector<Event> VehicleAccess::gc(double now, long long ts_ms) {
    auto events = PlateRecognition::gc(now, ts_ms);
    crosser.forget(seen_keys(seen));
    return events;
}

void VehicleAccess::reset() {
    PlateRecognition::reset();
    crosser.forget({});
}

std::vector<Event> VehicleAccess::overstays(long long ts_ms) {
    std::vector<Event> events;
    bool changed = false;
    if (!inside) return events;
    for (const auto& plate : inside->keys()) {  // list(items()): entries are removed while iterating
        json* infop = inside->get(plate);
        if (!infop) continue;
        json since = get_or_null(*infop, "since");
        long long since_ms = py_truthy(since) ? py_int(since).value_or(ts_ms) : ts_ms;
        double stay = (static_cast<double>(ts_ms) - static_cast<double>(since_ms)) / 1000.0;
        bool alerted = py_truthy(get_or_null(*infop, "alerted"));
        // alert_on applies to overstays too (2026-11-20: a blacklist-only rule reported unknown / white plates)
        auto li = lists.find(plate);
        json lv = li == lists.end() ? json() : get_or_null(li->second, "list");
        json lst = (lv.is_string() && (lv == "white" || lv == "black")) ? lv : json();
        if (stay > keep_days * 86400.0) {
            inside->erase(plate);  // never seen leaving (missed read / other gate): forget after a week
            changed = true;
        } else if (stay >= max_stay_s && !alerted && alerting_pass(lst, plate)) {
            if (infop->is_object()) (*infop)["alerted"] = true;
            changed = true;
            std::string disp = format_plate(plate);
            json cls = get_or_null(*infop, "cls");
            Event ev = make_event(ts_ms, nullptr,
                                  {{"plate", plate}, {"plate_display", disp}, {"stay_s", py_round_int(stay)},
                                   {"event", "overstay"}, {"max_stay_h", py_round(max_stay_s / 3600.0, 2)},
                                   {"vehicle_class", cls}},
                                  "Xe đỗ quá thời gian: " + disp, std::nullopt, false);
            ev.severity = "warning";
            ev.label = disp;
            events.push_back(ev);
        }
    }
    if (changed) save();
    return events;
}

std::vector<Event> VehicleAccess::maybe_fire(const TrackKey& key_in, long long, double, bool gone) {
    TrackKey key = root(key_in);
    const auto* pp = passes.get(key);
    const json* d = decided.get(key);
    if (!pp || (!d && !gone)) return {};
    auto o = latest_box(key);
    if (!o) return {};
    auto p = *pp;
    passes.erase(key);
    json dcopy = d ? *d : json();
    auto events = access_event(key, *o, p.first, p.second, d ? &dcopy : nullptr);  // at the crossing time
    auto shot = shots.pop(key);
    for (auto& ev : events) {
        if (shot) ev.shot = *shot;
        ev.keys = keys_by_recency(key);
        ev.image_max_w = image_max_w;
    }
    if (shot && !shot->empty() && events.empty()) shot_discard.push_back(*shot);
    return events;
}

std::vector<Event> VehicleAccess::on_track_gone(const TrackKey& key, long long ts_ms) {
    auto events = PlateRecognition::on_track_gone(key, ts_ms);  // decides on the best read so far
    TrackKey r = root(key);
    double now = static_cast<double>(ts_ms) / 1000.0;
    bool alive = false;
    for (const auto& m : members_of(r))
        if (m != key && now - seen.get_or(m, -1e18) <= track_gc_s) alive = true;
    if (passes.contains(r) && !alive) {  // crossed, but no plate read at all
        auto e = maybe_fire(r, ts_ms, now, true);
        events.insert(events.end(), e.begin(), e.end());
    }
    return events;
}

std::vector<Event> VehicleAccess::access_event(const TrackKey&, const Obj& o, const std::string& direction, long long ts_ms,
                                               const json* d) {
    load();
    bool entering = direction == in_dir;
    json pj = d ? get_or_null(*d, "plate") : json();
    std::string plate = py_truthy(pj) ? py_str(pj) : "";
    json lst = d ? get_or_null(*d, "list") : json();
    json extra = {{"event", entering ? "in" : "out"},
                  {"vehicle_class", o.cls},
                  {"plate", plate.empty() ? json() : json(plate)},
                  {"plate_display", plate.empty() ? json() : json(format_plate(plate))},
                  {"list", py_truthy(lst) ? lst : (plate.empty() ? json() : json("unknown"))},
                  {"owner", d ? get_or_null(*d, "owner") : json()}};
    // brand / colour / seats of the vehicle: added by CameraRules::add_vehicle_attrs (every vehicle event)
    if (!plate.empty()) {
        if (entering) {
            inside->set(plate, json{{"since", ts_ms}, {"cls", o.cls}});
            while (inside->size() > max_inside) inside->erase(inside->begin());  // never seen leaving: the oldest
        } else {
            auto prev = inside->pop(plate);
            if (prev) {
                json since = get_or_null(*prev, "since");
                if (py_truthy(since))
                    extra["stay_s"] = py_round_int((static_cast<double>(ts_ms) - static_cast<double>(py_int(since).value_or(ts_ms))) / 1000.0);
            }
        }
        save();
    }
    extra["inside"] = inside->size();
    if (!alerting_pass(lst, plate)) return {};
    std::string word = entering ? "vào" : "ra";
    std::string t, sev;
    if (plate.empty()) {
        t = "Xe " + word + " (không đọc được biển)";
        sev = "info";
    } else if (lst == "black") {
        t = "Xe danh sách đen " + word + ": " + format_plate(plate);
        sev = "critical";
    } else if (lst != "white" && alert_on == "unknown") {
        t = "Xe lạ " + word + ": " + format_plate(plate);
        sev = "warning";
    } else {
        t = "Xe " + word + ": " + format_plate(plate);
        sev = "info";
    }
    if (extra.contains("stay_s")) t += " (đỗ " + hms(extra["stay_s"].get<double>()) + ")";
    Event ev = make_event(ts_ms, &o, extra, t,
                          plate.empty() ? std::nullopt : std::optional<std::string>(format_plate(plate)));
    json cs = get_or_null(cfg, "severity");
    ev.severity = sev == "critical" ? sev : (py_truthy(cs) ? py_str(cs) : sev);
    return {ev};
}

bool VehicleAccess::alerting_pass(const json& lst, const std::string&) const {
    if (lst == "black") return true;
    if (alert_on == "blacklist") return false;
    if (alert_on == "unknown") return lst != "white";  // unread plates are "unknown" too
    return true;
}

json VehicleAccess::shapes() const {
    if (!line) return json::array();
    std::pair<long long, long long> n = last_ts ? counters->today(id, last_ts) : std::make_pair(0LL, 0LL);
    return json::array({{{"points", points_json({line->first, line->second})},
                         {"label", name + " · Vào " + std::to_string(n.first) + " · Ra " + std::to_string(n.second)},
                         {"color", violating.empty() ? ZONE_COLOR : ALERT_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

json VehicleAccess::counter() const {
    json c = line_counter(*counters, id, last_ts);
    c["values"]["inside"] = inside ? inside->size() : 0;
    return c;
}

// ------------------------------------------------------------------ speed
SpeedZone::SpeedZone(const json& rule, std::shared_ptr<RuleContext> c) : Rule(rule, std::move(c), *rule_type("speed")) {
    distance_m = std::max(0.0, cfg_float("distance_m", 0.0));
    limit = std::max(1.0, cfg_float("speed_limit_kmh", 30.0));
    min_traverse = std::min(1.0, std::max(0.2, cfg_float("min_traverse", 0.6)));
    read_plate = cfg_bool(cfg, "read_plate", false);
}

void SpeedZone::drop_track_state(const TrackKey& k) {
    enter.erase(k);
    last_in.erase(k);
    done.erase(k);
    plates.erase(k);
    first.erase(k);
    shot_asked.erase(k);
    if (auto sh = shots.pop(k); sh && !sh->empty()) shot_discard.push_back(*sh);
}

void SpeedZone::clear_track_state() {
    enter.clear();
    last_in.clear();
    done.clear();
    plates.clear();
    first.clear();
    shot_asked.clear();
    for (const auto& [k, req] : shots) shot_discard.push_back(req);
    shots.clear();
}

void SpeedZone::set_shot(const TrackKey& key, const std::string& req, long long, const json&,
                         const std::optional<TrackKey>&) {
    if (auto old = shots.pop(key); old && !old->empty()) shot_discard.push_back(*old);
    shots.set(key, req);
}

bool SpeedZone::active(long long ts_ms) const { return distance_m > 0 && Rule::active(ts_ms); }

std::vector<Event> SpeedZone::on_attr(const Attr& a, long long ts_ms, double) {
    if (!read_plate || a.kind != "plate" || !a.cls || a.cls->empty()) return {};
    // only tracks this rule has seen (C3): a read of a track it never tracked (another class, below the confidence)
    // would stay in `plates` for ever (Python: the same leak; per-track state is dropped at the track GC only)
    TrackKey k{*a.cls, a.track};
    if (!seen.contains(k)) return {};
    auto read = PlateRead::from(a);
    if (!read) return {};
    const PlateRead* cur = plates.get(k);
    if (!cur || better(*read, *cur)) plates.set(k, *read);  // the plate_recognition rule: the best read, no voting
    return {};
}

std::optional<std::set<TrackKey>> SpeedZone::plate_tracks(const std::vector<Obj>& objs) {
    std::set<TrackKey> out;
    for (const Obj& o : objs)
        if (classes.count(o.cls) && seen.contains(o.key()) && !done.contains(o.key())) out.insert(o.key());
    return out;
}

std::optional<std::string> SpeedZone::plate_of(const TrackKey& k) const {
    const PlateRead* r = plates.get(k);
    if (!r) return std::nullopt;
    return r->text;
}

std::optional<double> SpeedZone::traverse(Point a, Point b) const {
    double vx = b.x - a.x, vy = b.y - a.y;
    double moved = std::hypot(vx, vy);
    if (moved < 1e-4 || !polygon || polygon->empty()) return std::nullopt;
    double ux = vx / moved, uy = vy / moved;
    double lo = 0, hi = 0;
    bool firstp = true;
    for (const auto& p : *polygon) {
        double v = p.x * ux + p.y * uy;
        lo = firstp ? v : std::min(lo, v);
        hi = firstp ? v : std::max(hi, v);
        firstp = false;
    }
    double extent = hi - lo;
    return extent > 1e-6 ? moved / extent : 0.0;
}

// LiveView label of a vehicle the rule watches: "Xe máy - 42 km/h" (2026-11-23: the user wants the vehicle type and
// its speed on the live box, not the detector confidence). In the zone the speed so far (entry -> now, the same formula
// as the measurement) once it covered live_traverse of the zone and live_min_s passed; the measured speed after.
std::string SpeedZone::speed_label(const std::string& cls, double kmh) { return class_label(cls) + " - " + fmt0(kmh) + " km/h"; }

std::optional<double> SpeedZone::live_speed(const Mark& a, const Mark& b) const {
    double dt = b.first - a.first;
    auto frac = traverse(a.second, b.second);
    if (dt < live_min_s || !frac || *frac < live_traverse) return std::nullopt;
    return distance_m * std::min(1.0, *frac) / dt * 3.6;
}

std::optional<double> SpeedZone::speed_of(const Mark& a, const Mark& b) const {
    double dt = b.first - a.first;
    auto frac = traverse(a.second, b.second);
    if (dt < 0.2 || !frac || *frac < min_traverse) return std::nullopt;
    return distance_m * std::min(1.0, *frac) / dt * 3.6;
}

std::vector<Event> SpeedZone::measure(const TrackKey& k, long long ts_ms, double now) {
    auto a = enter.pop(k);
    auto b = last_in.pop(k);
    auto shot = shots.pop(k);
    auto discard = [&] {
        if (shot && !shot->empty()) shot_discard.push_back(*shot);
    };
    if (!a || !b) {
        discard();
        return {};
    }
    auto v = speed_of(*a, *b);
    if (!v) {
        discard();
        return {};
    }
    done.set(k, now);
    last_speed = *v;
    count += 1;
    labels[k] = speed_label(k.cls, *v);
    if (*v <= limit) {
        discard();
        return {};
    }
    over += 1;
    auto oi = boxes.find(k);
    if (oi == boxes.end() || !can_fire(k, now)) {
        discard();
        return {};
    }
    violating.insert(k);
    auto plate = plate_of(k);
    json extra = {{"speed_kmh", py_round(*v, 1)}, {"limit_kmh", limit}, {"vehicle_class", oi->second.cls},
                  {"duration_s", py_round(b->first - a->first, 2)}, {"distance_m", distance_m}};
    if (plate) {
        extra["plate"] = *plate;
        extra["plate_display"] = format_plate(*plate);
    }
    std::string t = "Vượt tốc độ: " + fmt0(*v) + " km/h (giới hạn " + fmt0(limit) + ")" +
                    (plate ? " · " + format_plate(*plate) : std::string());
    Obj o = oi->second;
    Event ev = make_event(ts_ms, &o, extra, t, speed_label(o.cls, *v));
    if (shot) ev.shot = *shot;  // the vehicle in the zone (realigned to that frame), see `shots`
    ev.keys = {k};
    return {ev};
}

std::vector<Event> SpeedZone::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        if (!first.contains(k)) {  // ID switch / class flip mid-zone: keep the entry (else min_traverse fails)
            first.set(k, now);
            auto prev = inherit_track(o, now, present, enter);
            if (prev) {
                last_in.erase(*prev);
                if (auto pl = plates.pop(*prev)) plates.set(k, *pl);
                if (auto sh = shots.pop(*prev)) shots.set(k, *sh);
                if (shot_asked.pop(*prev)) shot_asked.set(k, true);
            }
        }
        if (o.held || done.contains(k)) continue;
        if (in_zone(o)) {
            const Mark& e = enter.setdefault(k, {now, o.anchor()});
            last_in.set(k, {now, o.anchor()});
            if (auto v = live_speed(e, {now, o.anchor()})) labels[k] = speed_label(o.cls, *v);
            if (!shot_asked.contains(k)) {
                auto frac = traverse(e.second, o.anchor());
                if (frac && *frac >= min_traverse) {
                    shot_asked.set(k, true);
                    shot_wanted.push_back(k);
                }
            }
        } else if (enter.contains(k) && (!last_in.contains(k) || now - last_in.at(k).first > exit_grace_s)) {
            // a track that inherited an entry (ID switch) but was never inside itself has no last_in: Python raises a
            // KeyError here every frame (the rule's whole frame is lost); measure() drops the entry instead (C3)
            auto e = measure(k, ts_ms, now);
            events.insert(events.end(), e.begin(), e.end());
        }
    }
    std::vector<TrackKey> lost;
    for (const auto& [k, _] : enter)
        if (!present.count(k) && last_in.contains(k) && !done.contains(k)) lost.push_back(k);
    for (const auto& k : lost)
        if (now - seen.get_or(k, -1e18) >= lost_s) {
            auto e = measure(k, ts_ms, now);  // left the frame inside the zone
            events.insert(events.end(), e.begin(), e.end());
        }
    for (auto it = violating.begin(); it != violating.end();) {
        if (!seen.contains(*it))
            it = violating.erase(it);
        else
            ++it;
    }
    std::string last = last_speed ? " · Gần nhất " + fmt0(*last_speed) + " km/h" : std::string();
    texts = {name + ": Giới hạn " + fmt0(limit) + " km/h · Đo " + std::to_string(count) + " xe, vượt " +
             std::to_string(over) + last};
    return events;
}

json SpeedZone::counter() const {
    json values = {{"measured", count}, {"over", over}, {"limit_kmh", py_round_int(limit)}};
    if (last_speed) values["last_kmh"] = py_round_int(*last_speed);
    return {{"values", values}};
}

std::vector<Event> SpeedZone::on_track_gone(const TrackKey& key, long long ts_ms) {
    if (enter.contains(key) && !done.contains(key)) return measure(key, ts_ms, static_cast<double>(ts_ms) / 1000.0);
    return {};
}

// ------------------------------------------------------------------ parking occupancy
ParkingOccupancy::ParkingOccupancy(const json& rule, std::shared_ptr<RuleContext> c)
    : Rule(rule, std::move(c), *rule_type("parking_occupancy")) {
    capacity = std::max(1, cfg_int("capacity", 10));
    min_stay_s = std::max(0.0, cfg_float("min_stay_s", 10.0));
    sustain_s = std::max(0.0, cfg_float("sustain_s", 30.0));
    alert_free = cfg_bool(cfg, "alert_free", true);
}

void ParkingOccupancy::drop_track_state(const TrackKey& k) {
    enter.erase(k);
    out_since.erase(k);
    first.erase(k);
}

void ParkingOccupancy::clear_track_state() {
    enter.clear();
    out_since.clear();
    first.clear();
}

void ParkingOccupancy::reset() {
    Rule::reset();
    parked = 0;
    full = false;
    change_since.reset();
}

std::vector<Event> ParkingOccupancy::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::vector<Obj> cand;
    std::set<TrackKey> present;
    for (const Obj& o : objs) present.insert(o.key());
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        if (!first.contains(k)) {  // re-tracked parked vehicle: keeps its parking time (any vehicle class)
            first.set(k, now);
            inherit_track(o, now, present, enter, exit_grace_s, false);
        }
        if (in_zone(o)) {
            enter.setdefault(k, now);
            out_since.erase(k);
        } else if (enter.contains(k)) {
            if (now - out_since.setdefault(k, now) > exit_grace_s) {
                enter.erase(k);
                out_since.erase(k);
            }
        }
        if (enter.contains(k) && !out_since.contains(k) && now - enter.at(k) >= min_stay_s) cand.push_back(o);
    }
    // one vehicle seen as car and truck at once: count it once
    std::vector<Obj> pk;
    for (size_t i = 0; i < cand.size(); ++i) {
        bool dup = false;
        for (size_t j = 0; j < i && !dup; ++j) dup = cand[j].cls != cand[i].cls && iou(cand[j], cand[i]) >= same_vehicle_iou;
        if (!dup) pk.push_back(cand[i]);
    }
    parked = static_cast<int>(pk.size());
    counters->add_sample(id, camera_id, ts_ms, parked);
    int free_n = std::max(0, capacity - parked);
    bool now_full = parked >= capacity;
    if (now_full != full) {
        if (!change_since) change_since = now;
        if (now - *change_since >= sustain_s) {
            full = now_full;
            change_since.reset();
            if (now_full || alert_free) {
                std::string t = now_full ? "Bãi đỗ đã đầy (" + std::to_string(parked) + "/" + std::to_string(capacity) + ")"
                                         : "Bãi đỗ có chỗ trống (" + std::to_string(free_n) + "/" + std::to_string(capacity) + ")";
                Event ev = make_event(ts_ms, nullptr,
                                      {{"status", now_full ? "full" : "free"}, {"parked", parked}, {"free", free_n},
                                       {"capacity", capacity}},
                                      t);
                ev.bbox = union_box(pk);
                ev.severity = now_full ? "warning" : "info";
                events.push_back(ev);
            }
        }
    } else {
        change_since.reset();
    }
    violating.clear();
    if (full)
        for (const Obj& o : pk) violating.insert(o.key());
    texts = {name + ": Đang đỗ " + std::to_string(parked) + "/" + std::to_string(capacity) + " · Còn trống " +
             std::to_string(free_n)};
    return events;
}

}  // namespace aibox
