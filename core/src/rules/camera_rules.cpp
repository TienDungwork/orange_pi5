#include "camera_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "plates.hpp"

namespace aibox {

static const char* LOGN = "aibox.rules";

const std::vector<std::string> FACE_CLASSES = {"person", "head"};
const std::map<std::string, std::string> IDENTITY_COLORS = {
    {"staff", "#22c55e"}, {"vip", "#f59e0b"}, {"blacklist", "#dc2626"}, {"stranger", "#f97316"},
    // head tracks not recognised, by this frame's head box: bad (no usable face) red, good (waiting for recognition)
    // yellow
    {"head_bad", "#ef4444"}, {"head_good", "#eab308"}};
// every head / person track that is not recognised as a registered person (yet) is a stranger on the LiveView, from its
// first frame, good or bad head, voted or not (2026-10-22 owner decision; before: "Đang nhận diện…" / "Chưa thấy mặt")
const char* STRANGER_LABEL = "Người lạ";
const char* PENDING_LABEL = STRANGER_LABEL;
const char* NO_FACE_LABEL = STRANGER_LABEL;

CameraRules::CameraRules(std::string cid, std::vector<std::shared_ptr<Rule>> rs)
    : camera_id(std::move(cid)), rules(std::move(rs)) {
    for (auto& r : rules)
        if (auto* f = dynamic_cast<FaceVoting*>(r.get())) face_rules.push_back(f);
}

void CameraRules::adopt_history(CameraRules& old) {
    std::scoped_lock lk(hist_mu_, old.hist_mu_);
    history_ = old.history_;
    first_seen_ = old.first_seen_;
    vehicle_attrs = old.vehicle_attrs;  // the vehicles still in view keep their brand / colour / seats
}

std::vector<Event> CameraRules::on_boxes(const Boxes& msg) {
    last_ts = msg.ts;
    {
        std::lock_guard<std::mutex> lk(hist_mu_);
        std::map<TrackKey, Obj> frame;
        for (const Obj& o : msg.objs)
            if (!o.held) frame[o.key()] = o;  // the last box of a key wins (dict comprehension)
        history_.emplace_back(msg.ts, std::move(frame));
        // also bounded when the frame time stops advancing / steps back (no ts, clock step): 15 s at 30 fps < 1024
        while (!history_.empty() && (msg.ts - history_.front().first > HISTORY_MS || history_.size() > 1024))
            history_.pop_front();
        if (!face_rules.empty()) {
            for (const Obj& o : msg.objs)
                if (std::find(FACE_CLASSES.begin(), FACE_CLASSES.end(), o.cls) != FACE_CLASSES.end())
                    first_seen_.emplace(o.key(), msg.ts);
            if (first_seen_.size() > 512) {  // forget tracks that ended long ago
                std::set<TrackKey> live;
                for (const Obj& o : msg.objs) live.insert(o.key());
                for (auto it = first_seen_.begin(); it != first_seen_.end();) {
                    if (!live.count(it->first) && !(msg.ts - it->second < 120000))
                        it = first_seen_.erase(it);
                    else
                        ++it;
                }
            }
        }
    }
    vehicle_attrs.on_boxes(msg.ts, msg.objs);
    if (msg.w > 0 && msg.h > 0)
        for (auto& r : rules) {
            r->set_frame_aspect(static_cast<double>(msg.w) / msg.h);  // person_down: pixel shapes
            r->set_frame_size(msg.w, msg.h);
        }
    std::vector<Event> events;
    for (auto& r : rules) {
        try {
            auto e = r->process(msg.ts, msg.objs);
            events.insert(events.end(), e.begin(), e.end());
        } catch (const std::exception& ex) {
            LOGE(LOGN, "rule %s (%s) failed: %s", py_str(r->id).c_str(), r->type.c_str(), ex.what());
        }
    }
    for (auto& ev : events) add_vehicle_attrs(ev);
    return events;
}

std::vector<Event> CameraRules::on_attr(const Attr& a) {
    long long ts = (a.ts && *a.ts) ? *a.ts : last_ts;
    std::vector<Event> events;
    vehicle_attrs.on_attr(a, ts);  // kind vehicle_attr only (the rules still see every attr)
    for (auto& r : rules) {
        try {
            auto e = r->attr(a, ts);
            events.insert(events.end(), e.begin(), e.end());
        } catch (const std::exception& ex) {
            LOGE(LOGN, "rule %s (%s) attr failed: %s", py_str(r->id).c_str(), r->type.c_str(), ex.what());
        }
    }
    for (auto& ev : events) add_vehicle_attrs(ev);
    return events;
}

std::optional<BBox> CameraRules::box_at(const std::vector<TrackKey>& keys, long long ts, long long max_gap_ms) const {
    std::lock_guard<std::mutex> lk(hist_mu_);
    for (const auto& key : keys) {
        std::optional<std::pair<long long, const Obj*>> before, after;
        for (const auto& [t, objs] : history_) {
            auto it = objs.find(key);
            if (it == objs.end()) continue;
            if (t <= ts) {
                before = std::make_pair(t, &it->second);
            } else if (!after) {
                after = std::make_pair(t, &it->second);
                break;
            }
        }
        if (before && before->first == ts) return before->second->frame_bbox();  // the snapped frame was processed
        if (before && after && after->first - before->first <= 2 * max_gap_ms) {
            long long t0 = before->first, t1 = after->first;
            double f = static_cast<double>(ts - t0) / static_cast<double>(std::max(1LL, t1 - t0));
            BBox a = before->second->frame_bbox(), b = after->second->frame_bbox();
            return BBox{py_round(a.x + f * (b.x - a.x), 4), py_round(a.y + f * (b.y - a.y), 4),
                        py_round(a.w + f * (b.w - a.w), 4), py_round(a.h + f * (b.h - a.h), 4)};
        }
        std::optional<std::pair<long long, const Obj*>> near;
        for (const auto* p : {&before, &after}) {
            if (!*p) continue;
            if (!near || std::llabs((*p)->first - ts) < std::llabs(near->first - ts)) near = **p;
        }
        if (near && std::llabs(near->first - ts) <= max_gap_ms) return near->second->frame_bbox();
    }
    return std::nullopt;
}

std::pair<std::vector<std::pair<Rule*, TrackKey>>, std::vector<std::string>> CameraRules::take_shots() {
    std::vector<std::pair<Rule*, TrackKey>> want;
    std::vector<std::string> drop;
    for (auto& r : rules) {
        for (const auto& k : r->shot_wanted) want.emplace_back(r.get(), k);
        r->shot_wanted.clear();
        drop.insert(drop.end(), r->shot_discard.begin(), r->shot_discard.end());
        r->shot_discard.clear();
    }
    return {want, drop};
}

std::set<TrackKey> CameraRules::violating() const {
    std::set<TrackKey> out;
    for (const auto& r : rules) out.insert(r->violating.begin(), r->violating.end());
    return out;
}

// a face rule that looks at frames: zone functions without a drawn zone are idle (Rule::active)
static bool face_rule_usable(const Rule& r) { return !(r.info.zone_required && !r.polygon); }

std::optional<std::map<std::string, std::optional<std::vector<int>>>> CameraRules::crop_only(const std::vector<Obj>& objs) {
    std::vector<Rule*> readers;
    for (auto& r : rules)
        if (r->reads_plates()) readers.push_back(r.get());
    if (readers.empty() && face_rules.empty()) return std::nullopt;
    std::map<std::string, std::optional<std::set<int>>> want;
    if (!readers.empty())
        for (const auto& c : VEHICLE_CLASSES) want[c] = std::set<int>();
    for (Rule* r : readers)  // aioc plates also read buses / trucks (4-class detector)
        for (const auto& c : r->classes)
            if (c == "bus" || c == "truck") want.emplace(c, std::set<int>());
    // face classes: only tracks whose box (anchor, as the rules test it) is inside the zone of an active face rule go
    // to face_det / face_emb; a face rule without a zone = every track of its classes; inactive (schedule) = none
    for (const FaceVoting* f : face_rules) {
        if (!face_rule_usable(*f)) continue;
        for (const auto& c : f->classes) {
            if (std::find(FACE_CLASSES.begin(), FACE_CLASSES.end(), c) == FACE_CLASSES.end()) continue;
            auto it = want.emplace(c, std::set<int>()).first;
            if (!it->second || !f->was_active) continue;
            if (!f->polygon) {
                it->second = std::nullopt;
                continue;
            }
            for (const Obj& o : objs)
                if (o.cls == c && f->in_zone(o)) it->second->insert(o.track);
        }
    }
    for (Rule* r : readers) {
        if (!r->was_active) continue;  // outside its schedule: reads nothing
        auto keys = r->plate_tracks(objs);
        for (const auto& c : r->classes) {
            auto it = want.find(c);
            if (it == want.end() || !it->second) continue;
            if (!keys) {
                it->second = std::nullopt;
            } else {
                for (const auto& k : *keys)
                    if (k.cls == c) it->second->insert(k.track);
            }
        }
    }
    std::map<std::string, std::optional<std::vector<int>>> out;
    for (const auto& [c, v] : want)
        out[c] = v ? std::optional<std::vector<int>>(std::vector<int>(v->begin(), v->end())) : std::nullopt;
    return out;
}

std::vector<int> CameraRules::known_tracks(const std::string& cls) const {
    double now = static_cast<double>(last_ts) / 1000.0;
    std::set<int> out;
    for (const FaceVoting* r : face_rules) {
        for (const auto& [key, d] : r->decided) {
            if (key.cls != cls) continue;
            std::string st = py_str(get_or_null(d, "status"));
            if (st == "known") {
                out.insert(key.track);
            } else if (st == "stranger" && key.cls == "person") {  // head tracks: the engine's 1 s window
                auto it = r->vote_t.find(key);
                if (it != r->vote_t.end() && !it->second.empty() && now - it->second.back() < STRANGER_PAUSE_S)
                    out.insert(key.track);
            }
        }
    }
    return {out.begin(), out.end()};
}

const json* CameraRules::identity(const Obj& o) const {
    for (const FaceVoting* r : face_rules) {
        auto it = r->decided.find(o.key());
        if (it != r->decided.end() && py_truthy(it->second)) return &it->second;
    }
    return nullptr;
}

std::pair<std::string, std::optional<std::string>> CameraRules::display(const Obj& o) const {
    const json* d = face_rules.empty() ? nullptr : identity(o);
    if (d) {
        if (py_str(get_or_null(*d, "status")) != "known") return {STRANGER_LABEL, unrecognised_color(o)};
        json c = get_or_null(*d, "category");
        std::string cat = py_truthy(c) ? py_str(c) : "staff";
        json n = get_or_null(*d, "name");
        std::string name = py_truthy(n) ? py_str(n) : "?";
        std::string label;
        if (cat == "vip") {
            label = "VIP · " + name;
        } else if (cat == "blacklist") {
            label = "DS đen · " + name;
        } else {
            json code = get_or_null(*d, "employee_code");
            label = py_truthy(code) ? name + " · " + py_str(code) : name;
        }
        auto it = IDENTITY_COLORS.find(cat);
        return {label, it != IDENTITY_COLORS.end() ? it->second : IDENTITY_COLORS.at("staff")};
    }
    std::string label = label_for(o);
    bool face_cls = false;  // a class a face rule looks at (head boxes when the camera runs head_det)
    for (const FaceVoting* f : face_rules) face_cls = face_cls || f->classes.count(o.cls);
    bool fallback = label == o.cls + " " + std::to_string(o.track);  // no rule label
    if (face_cls && fallback) return {STRANGER_LABEL, unrecognised_color(o)};
    // no rule label: the Vietnamese class name, without the track id ("Ô tô", not "car 1139")
    if (fallback) return {class_label(o.cls), std::nullopt};
    return {label, std::nullopt};
}

std::string class_label(const std::string& cls) {
    static const std::map<std::string, std::string> names = {
        {"person", "Người"}, {"head", "Người"},    {"face", "Khuôn mặt"}, {"car", "Ô tô"},  {"motorbike", "Xe máy"},
        {"bicycle", "Xe đạp"}, {"bus", "Xe buýt"}, {"truck", "Xe tải"},   {"fire", "Lửa"},  {"smoke", "Khói"},
        {"plate", "Biển số"}};
    auto it = names.find(cls);
    return it != names.end() ? it->second : cls;
}

std::string CameraRules::unrecognised_color(const Obj& o) {
    // head boxes carry the head detector's good / bad channel; person boxes (coco6) none: the stranger colour
    if (!o.good) return IDENTITY_COLORS.at("stranger");
    return IDENTITY_COLORS.at(*o.good ? "head_good" : "head_bad");
}

// A box is published only while the centre of its displayed box is inside the zone of at least one function using
// its class: its polygon, or for a line-only function a band of LINE_BAND around the line (2026-10-27: a junction
// with one counting line showed every vehicle of the frame); a function with neither covers the full frame. Several
// functions: the union of their zones; face, intrusion, plates... all alike, and a vehicle with a plate label is
// hidden too once it left the zone (2026-10-26). A class no function uses is shown only inside a drawn zone. Zone
// functions without a drawn zone do not count. Display only: the rules still see every object.
bool CameraRules::hidden(const Obj& o) const {
    const Point c = o.center();
    bool zoned = false, watched = false, in_any = false;
    for (const auto& r : rules) {
        if (!face_rule_usable(*r)) continue;
        const bool mine = r->classes.count(o.cls) > 0;
        watched = watched || mine;
        bool inside;
        if (r->polygon)
            inside = in_polygon(c, r->polygon);
        else if (r->line)
            inside = distance_to_segment(*r->line, c) <= LINE_BAND;
        else if (mine)
            return false;
        else
            continue;
        zoned = true;
        if (inside) {
            if (mine) return false;
            in_any = true;
        }
    }
    if (!watched) return zoned && !in_any;
    return zoned;
}

// The functions a displayed box concerns (Nx object attributes "Function" / "Zone" / "Line", searchable): every active
// function using the box's class (Rule::classes) whose zone holds the centre of the box, or for a line-only function
// within LINE_BAND of its line - the same test as hidden(), so each shown box of a watched class has an entry once any
// function watches it - or with neither (whole frame: plate / face recognition, fire, person down...). Zone functions
// without a drawn zone and functions outside their schedule (was_active) do not count. Entry, in rule order:
// {"rule_id", "type" (rule type), "zone": rule name (polygon functions) | "line": rule name (line functions), plus the
// function's box_facts ("dwell_s" in the zone, "dir" of the line crossing)}. The name is the one given to the function
// (web / Nx figure label); "" when it has none (the catalog title is Vietnamese, the plugin names it in English).
json CameraRules::concerns(const Obj& o) const {
    json out = json::array();
    const Point c = o.center();
    const TrackKey key = o.key();
    for (const auto& r : rules) {
        if (!r->was_active || !face_rule_usable(*r) || !r->classes.count(o.cls)) continue;
        json item = {{"rule_id", r->id}, {"type", r->type}};
        if (r->polygon) {
            if (!in_polygon(c, r->polygon)) continue;
            item["zone"] = r->name == r->title ? "" : r->name;  // "" = drawn but not named (Nx: the function name)
        } else if (r->line) {
            if (distance_to_segment(*r->line, c) > LINE_BAND) continue;
            item["line"] = r->name == r->title ? "" : r->name;
        }
        const json facts = r->box_facts(key, last_ts);
        if (facts.is_object())
            for (auto it = facts.begin(); it != facts.end(); ++it) item[it.key()] = it.value();
        out.push_back(std::move(item));
    }
    return out;
}

bool CameraRules::face_colour_wins(const Obj& o) const {
    // face rules own the colour of a recognised track (green / VIP / blacklist) and of any head box (red / yellow):
    // the generic violation red does not override it
    if (face_rules.empty() || std::find(FACE_CLASSES.begin(), FACE_CLASSES.end(), o.cls) == FACE_CLASSES.end())
        return false;
    if (o.good) return true;
    const json* d = identity(o);
    return d && py_str(get_or_null(*d, "status")) == "known";
}

std::string CameraRules::label_for(const Obj& o) const {
    for (const auto& r : rules) {
        auto it = r->labels.find(o.key());
        if (it != r->labels.end() && !it->second.empty()) return it->second;
    }
    return o.cls + " " + std::to_string(o.track);
}

json CameraRules::shapes() const {
    json out = json::array();
    for (const auto& r : rules)
        if (r->was_active)
            for (const auto& s : r->shapes()) out.push_back(s);
    return out;
}

// Anchor of a counter (where the Nx counter object is drawn, its top-left corner): the midpoint of the function's line,
// else the top-left corner of its zone's bounding box, else stacked down the top-left corner of the frame. A counter
// on the anchor of an earlier one goes below it.
json CameraRules::counters() const {
    static constexpr double step = 0.07;  // ~ one counter label
    json out = json::array();
    std::vector<Point> used;
    int free_slot = 0;
    for (const auto& r : rules) {
        if (!r->was_active) continue;
        json c = r->counter();
        if (!c.is_object()) continue;
        Point a{0.01, 0.01 + step * free_slot};
        if (r->line) {
            a = {(r->line->first.x + r->line->second.x) / 2, (r->line->first.y + r->line->second.y) / 2};
        } else if (r->polygon && !r->polygon->empty()) {
            a = r->polygon->front();
            for (const Point& p : *r->polygon) a = {std::min(a.x, p.x), std::min(a.y, p.y)};
        } else {
            ++free_slot;
        }
        for (bool moved = true; moved;) {
            moved = false;
            for (const Point& u : used)
                if (std::fabs(u.x - a.x) < 0.02 && std::fabs(u.y - a.y) < step / 2) {
                    a.y += step;
                    moved = true;
                }
        }
        used.push_back(a);
        c["rule_id"] = r->id;
        c["type"] = r->type;
        c["name"] = r->name;
        c["anchor"] = {{"x", py_round(std::clamp(a.x, 0.0, 1.0), 4)}, {"y", py_round(std::clamp(a.y, 0.0, 1.0), 4)}};
        out.push_back(c);
    }
    return out;
}

std::vector<std::string> CameraRules::texts() const {
    std::vector<std::string> out;
    for (const auto& r : rules) out.insert(out.end(), r->texts.begin(), r->texts.end());
    return out;
}

// ------------------------------------------------------------------ vehicle attributes
const VehicleAttrs* CameraRules::attrs_of(const std::vector<TrackKey>& keys) const {
    std::vector<TrackKey> cands;
    auto add = [&cands](const TrackKey& k) {
        if (std::find(cands.begin(), cands.end(), k) == cands.end()) cands.push_back(k);
    };
    for (const TrackKey& k : keys) {
        add(k);
        // the plate rules link a vehicle's tracks too (class flips car <-> motorbike, ID switches)
        for (const auto& r : rules)
            if (const auto* p = dynamic_cast<const PlateRecognition*>(r.get()))
                for (const TrackKey& m : p->members_of(p->root(k))) add(m);
    }
    const VehicleAttrs* best = nullptr;
    for (const TrackKey& k : cands) {
        const VehicleAttrs* v = vehicle_attrs.find(k);
        if (v && (!best || v->conf > best->conf)) best = v;
    }
    return best;
}

json CameraRules::box_attrs(const Obj& o) const {
    if (!is_vehicle_class(o.cls)) return nullptr;
    if (const VehicleAttrs* v = attrs_of(std::vector<TrackKey>{o.key()})) {
        json b = v->box();
        if (!b.empty()) return b;
    }
    // the attribute model reads cars only (manifest crop_of)
    if (attrs_expected && o.cls == "car" && vehicle_attrs.pending(o.key(), last_ts)) return json{{"pending", true}};
    return nullptr;
}

void CameraRules::add_vehicle_attrs(Event& ev) const {
    if (ev.own_attrs) return;
    std::vector<TrackKey> keys;
    if (ev.cls && ev.track) keys.push_back(TrackKey{*ev.cls, *ev.track});
    for (const TrackKey& k : ev.keys)
        if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
    bool vehicle = false;
    for (const TrackKey& k : keys) vehicle = vehicle || is_vehicle_class(k.cls);
    if (!vehicle) return;
    const VehicleAttrs* v = attrs_of(keys);
    if (!v) return;
    if (!ev.extra.is_object()) ev.extra = json::object();
    const json d = v->details();
    for (auto it = d.begin(); it != d.end(); ++it) ev.extra[it.key()] = it.value();
}

}  // namespace aibox
