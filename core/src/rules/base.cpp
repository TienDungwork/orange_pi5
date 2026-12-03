#include "base.hpp"

#include "camera_rules.hpp"  // class_label

#include <algorithm>
#include <cmath>

namespace aibox {

const char* ZONE_COLOR = "#f59e0b";
const char* ALERT_COLOR = "#ef4444";
const std::vector<std::string> VEHICLE_CLASSES = {"car", "motorbike"};  // manifest vehicle_det

std::string source_event_id(const Event& ev) {
    std::string track = ev.track ? std::to_string(*ev.track) : "x";
    return "r" + py_str(ev.rule_id) + "-cam" + ev.camera_id + "-t" + track + "-" + std::to_string(ev.ts);
}

std::optional<bool> parse_save_image(const json& v) {
    if (!v.is_string()) return std::nullopt;
    const std::string& s = v.get_ref<const std::string&>();
    if (s == "always") return true;
    if (s == "never") return false;
    return std::nullopt;
}

// ------------------------------------------------------------------ RuleContext
const EmbMatrix& RuleContext::employee_matrix() {
    std::call_once(once_, [this] {
        struct Row {
            std::vector<float> v;
            size_t owner;
        };
        std::vector<Row> rows;
        for (size_t ei = 0; ei < employees.size(); ++ei) {
            json embs = get_or_null(employees[ei], "embeddings");
            if (!py_truthy(embs) || !embs.is_array()) continue;
            for (const json& vec : embs) {
                if (!vec.is_array()) continue;  // np.asarray(...).ravel() of a flat list
                std::vector<float> v;
                bool ok = true;
                for (const json& x : vec) {
                    auto f = py_float(x);
                    if (!f || x.is_string()) {
                        ok = false;
                        break;
                    }
                    v.push_back(to_f32(*f));
                }
                if (!ok || v.empty()) continue;
                double n2 = 0;
                for (float f : v) n2 += static_cast<double>(f) * f;
                float n = to_f32(std::sqrt(n2));
                if (!(n > 0)) continue;
                for (float& f : v) f = f / n;
                rows.push_back({std::move(v), ei});
            }
        }
        // mixed models: keep the most common dimension (ties: the smaller one)
        std::map<size_t, size_t> dims;
        for (const auto& r : rows) dims[r.v.size()]++;
        size_t common = 0, best = 0;
        for (const auto& [d, c] : dims)
            if (c > best) {
                best = c;
                common = d;
            }
        matrix_.dim = static_cast<int>(common);
        for (auto& r : rows) {
            if (r.v.size() != common) continue;
            matrix_.rows.insert(matrix_.rows.end(), r.v.begin(), r.v.end());
            matrix_.owners.push_back(r.owner);
        }
    });
    return matrix_;
}

// ------------------------------------------------------------------ schedule
std::optional<int> parse_hhmm(const json& s) {
    std::string str = strip(py_str(s));
    std::vector<std::string> parts;
    size_t i = 0;
    for (;;) {
        size_t j = str.find(':', i);
        parts.push_back(str.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    if (parts.size() < 2) return std::nullopt;
    auto h = py_int(json(parts[0])), m = py_int(json(parts[1]));
    if (!h || !m) return std::nullopt;
    // Python has big ints: an absurd hour ("99999999999999:00") never matches a minute of the day; computed in double
    // and saturated instead of a signed overflow
    double v = static_cast<double>(*h) * 60.0 + static_cast<double>(*m);
    return static_cast<int>(std::max(-1e9, std::min(1e9, v)));
}

Schedule::Schedule(const json& raw) {
    if (!raw.is_array()) return;
    for (const json& w : raw) {
        if (!w.is_object()) continue;
        Window win;
        json days = get_or_null(w, "days");
        if (!days.is_null()) {
            if (days.is_array())
                for (const json& d : days) {
                    auto v = py_int(d);
                    if (v) win.days.insert(static_cast<int>(((*v % 7) + 7) % 7));
                }
        } else {
            for (int d = 0; d < 7; ++d) win.days.insert(d);
        }
        const json* st = get(w, "start");
        const json* en = get(w, "end");
        auto start = parse_hhmm(st ? *st : json("00:00"));
        auto end = parse_hhmm(en ? *en : json("24:00"));
        if (!start || !end) continue;
        win.start = *start;
        win.end = *end;
        windows_.push_back(std::move(win));
    }
}

bool Schedule::active(long long ts_ms) const {
    if (windows_.empty()) return true;
    LocalTime lt = local_time(ts_ms);
    int day = lt.weekday, minute = lt.hour * 60 + lt.minute;
    for (const auto& w : windows_) {
        if (w.start < w.end) {
            if (w.days.count(day) && w.start <= minute && minute < w.end) return true;
        } else {  // overnight (or start == end: full day)
            if (w.days.count(day) && minute >= w.start) return true;
            if (w.days.count((day + 6) % 7) && minute < w.end) return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------ Rule
Rule::Rule(const json& rule, std::shared_ptr<RuleContext> c, const RuleTypeInfo& inf)
    : info(inf), type(inf.type), title(inf.title), ctx(c ? std::move(c) : std::make_shared<RuleContext>()) {
    id = get_or_null(rule, "id");
    camera_id = py_str(get_or_null(rule, "camera_id"));
    json cfgv = get_or_null(rule, "config");
    cfg = cfgv.is_object() ? cfgv : json::object();
    json nm = py_or(get_or_null(rule, "name"), get_or_null(cfg, "name"));
    name = py_truthy(nm) ? py_str(nm) : title;
    json et = get_or_null(rule, "event_type");
    event_type = py_truthy(et) ? py_str(et) : info.event_type;
    confidence = cfg_float("confidence", info.default_confidence);
    cooldown_s = cfg_float("cooldown_s", info.default_cooldown_s);
    // per object: one event per track per cooldown_s (2026-11-20; was max(cooldown_s, 300): a person crossing the line
    // again / re-entering a zone a minute later got no event). Zone dwell / person_down / queue waits fire once per
    // presence of the track on top of it (their own flags), so an object that simply stays is not reported again.
    track_cooldown_s = cfg_float("track_cooldown_s", cooldown_s);
    schedule = Schedule(get_or_null(cfg, "schedule"));
    polygon = polygon_or_none(get_or_null(cfg, "polygon"));
    json anchor = get_or_null(cfg, "anchor");
    point_mode = (py_truthy(anchor) && py_str(anchor) == "foot") ? "foot" : "center";
    for (const auto& c2 : config_classes(info, cfg)) classes.insert(c2);  // legacy bus / truck -> car
    fps = cfg_float("fps", 10.0);
    notify = py_truthy(get_or_null(cfg, "notify"));
    if (const json* ev = get(cfg, "events"); ev && !ev->is_null()) emit_events = py_truthy(*ev);
    save_image = parse_save_image(get_or_null(cfg, "save_image"));
    json sev = get_or_null(cfg, "severity");
    severity = py_truthy(sev) ? py_str(sev) : info.severity;
}

double Rule::cfg_float(const char* key, double def) const {
    const json* v = get(cfg, key);
    if (!v || v->is_null() || (v->is_string() && v->get_ref<const std::string&>().empty())) return def;
    return py_float(*v).value_or(def);
}

int Rule::cfg_int(const char* key, int def) const {
    // py_round_int saturates to long long; narrowed to int with saturation too (a config of 1e12 votes stays huge)
    long long v = py_round_int(cfg_float(key, static_cast<double>(def)));
    return static_cast<int>(std::max<long long>(-2147483647LL, std::min<long long>(2147483647LL, v)));
}

bool Rule::active(long long ts_ms) const {
    if (info.zone_required && !polygon) return false;
    return schedule.active(ts_ms);
}

std::vector<Event> Rule::process(long long ts_ms, const std::vector<Obj>& objs) {
    double now = static_cast<double>(ts_ms) / 1000.0;
    if (!active(ts_ms)) {
        if (was_active) reset();
        was_active = false;
        return {};
    }
    was_active = true;
    auto cands = candidates(now, objs);
    auto events = on_frame(ts_ms, now, cands);
    auto more = gc(now, ts_ms);
    events.insert(events.end(), more.begin(), more.end());
    if (!emit_events) events.clear();  // live only: the state above still advances (violating / LiveView colours)
    return events;
}

std::vector<Event> Rule::attr(const Attr& a, long long ts_ms) {
    if (!active(ts_ms)) return {};
    auto ev = on_attr(a, ts_ms, static_cast<double>(ts_ms) / 1000.0);
    if (!emit_events) ev.clear();
    return ev;
}

void Rule::reset() {
    violating.clear();
    texts.clear();
    clear_track_state();
}

std::vector<Obj> Rule::candidates(double now, const std::vector<Obj>& objs) {
    std::vector<Obj> out;
    for (const Obj& o : objs) {
        if (!classes.count(o.cls)) continue;
        TrackKey k = o.key();
        if (o.conf >= confidence) {
            confirmed_[k] = now;
        } else {
            auto it = confirmed_.find(k);
            double last = it == confirmed_.end() ? -1e18 : it->second;
            if (now - last > hold_confirm_s) continue;
            confirmed_[k] = now;
        }
        seen[k] = now;
        boxes[k] = o;
        out.push_back(o);
    }
    return out;
}

bool Rule::in_zone(const Obj& o) const { return in_polygon(point_mode == "foot" ? o.ground() : o.anchor(), polygon); }

std::vector<Event> Rule::gc(double now, long long ts_ms) {
    std::vector<Event> events;
    std::vector<TrackKey> stale;
    for (const auto& [k, t] : seen)
        if (now - t > track_gc_s) stale.push_back(k);
    for (const auto& k : stale) {
        auto ev = on_track_gone(k, ts_ms);
        events.insert(events.end(), ev.begin(), ev.end());
        seen.erase(k);
        boxes.erase(k);
        confirmed_.erase(k);
        violating.erase(k);
        labels.erase(k);
        drop_track_state(k);
    }
    for (auto it = track_last_.begin(); it != track_last_.end();) {
        if (now - it->second > track_cooldown_s)
            it = track_last_.erase(it);
        else
            ++it;
    }
    return events;
}

bool Rule::can_fire(const std::optional<TrackKey>& key, double now) const {
    bool rule_wide = !info.per_object || !key;
    if (rule_wide && rule_last_ && now - *rule_last_ < cooldown_s) return false;
    if (key) {
        auto it = track_last_.find(*key);
        double last = it == track_last_.end() ? -1e18 : it->second;
        if (now - last < track_cooldown_s) return false;
    }
    return true;
}

Event& Rule::urgent(Event& ev) const {
    ev.notify = notify;
    return ev;
}

Event Rule::make_event(long long ts_ms, const Obj* obj, const json& extra, const std::optional<std::string>& title_in,
                       const std::optional<std::string>& label_in, bool mark) {
    double now = static_cast<double>(ts_ms) / 1000.0;
    bool nt = notify;
    if (mark) {
        if (info.per_object && nt) {  // per-object rules: the cooldown spaces out notifications only
            if (notify_last_ && now - *notify_last_ < cooldown_s)
                nt = false;
            else
                notify_last_ = now;
        }
        rule_last_ = now;
        if (obj) track_last_[obj->key()] = now;
    }
    Event ev;
    ev.rule_id = id;
    ev.rule_type = type;
    ev.event_type = event_type;
    ev.severity = severity;
    ev.title = (title_in && !title_in->empty()) ? *title_in : title;
    ev.camera_id = camera_id;
    ev.ts = ts_ms;
    if (obj) {
        ev.track = obj->track;
        ev.cls = obj->cls;
        ev.conf = py_round(obj->conf, 4);
        ev.bbox = obj->bbox();
    }
    ev.extra = extra.is_object() ? extra : json::object();
    ev.polygon = polygon;
    ev.line = line;
    if (label_in && !label_in->empty()) {
        ev.label = label_in;
    } else if (obj) {
        auto it = labels.find(obj->key());
        if (it != labels.end() && !it->second.empty())
            ev.label = it->second;
        else
            ev.label = class_label(obj->cls);  // "Người", "Ô tô" (was "person 1402478087")
    }
    ev.notify = nt;
    ev.save_image = save_image;
    return ev;
}

std::optional<TrackKey> Rule::predecessor(const Obj& o, double now, const std::set<TrackKey>& present, double max_gap_s,
                                          double dist, bool same_family) const {
    bool moto = o.cls == "motorbike";
    std::optional<TrackKey> best;
    double best_d = 1e9;
    TrackKey ok = o.key();
    for (const auto& [k, t] : seen) {  // insertion order: the first of equally near tracks wins (Python dict)
        if (k == ok || present.count(k) || now - t > max_gap_s) continue;
        if (same_family && (k.cls == "motorbike") != moto) continue;
        if ((k.cls == "person") != (o.cls == "person")) continue;
        auto pi = boxes.find(k);
        if (pi == boxes.end()) continue;
        const Obj& p = pi->second;
        Point a = o.anchor(), b = p.anchor();
        double d = std::hypot(a.x - b.x, a.y - b.y);
        if (d <= dist * std::max({p.w, p.h, o.w, o.h}) && d < best_d) {
            best = k;
            best_d = d;
        }
    }
    return best;
}

bool Rule::same_object(const TrackKey& prev, const Obj& o, double now) const {
    auto pi = boxes.find(prev);
    if (pi == boxes.end()) return false;
    if (now - seen.get_or(prev, -1e18) > same_gap_s) return false;
    const Obj& p = pi->second;
    if (!(p.w > 0 && p.h > 0 && o.w > 0 && o.h > 0)) return false;
    const double rw = o.w / p.w, rh = o.h / p.h;
    const double lo = 1.0 / same_size_ratio, hi = same_size_ratio;
    if (rw < lo || rw > hi || rh < lo || rh > hi) return false;
    Point a = o.anchor(), b = p.anchor();
    return std::hypot(a.x - b.x, a.y - b.y) <= same_dist * std::max({p.w, p.h, o.w, o.h});
}

json Rule::shapes() const {
    json out = json::array();
    if (polygon)
        out.push_back({{"points", points_json(*polygon)},
                       {"label", name},
                       {"color", violating.empty() ? ZONE_COLOR : ALERT_COLOR},
                       {"rule_id", id},
                       {"type", type}});
    return out;
}

}  // namespace aibox
