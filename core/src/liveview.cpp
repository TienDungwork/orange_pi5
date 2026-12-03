#include "liveview.hpp"

#include <functional>
#include <set>

namespace aibox {

const std::map<std::string, std::string> CLASS_COLORS = {
    {"person", "#06b6d4"}, {"car", "#22c55e"},  {"motorbike", "#84cc16"}, {"bicycle", "#a3e635"},
    {"bus", "#10b981"},    {"truck", "#14b8a6"}, {"fire", "#f97316"},      {"smoke", "#94a3b8"},
    {"plate", "#eab308"},  {"face", "#8b5cf6"}};

const std::map<std::string, int> CLASS_IDS = {{"person", 0}, {"bicycle", 1}, {"car", 2},  {"motorbike", 3}, {"bus", 4},
                                              {"truck", 5},  {"fire", 6},    {"smoke", 7}, {"face", 8},      {"plate", 9}};

namespace {
// object keys in the order given (the order the Python dict literal / comprehension inserts them), then any others
nlohmann::ordered_json ordered(const json& v, const std::vector<const char*>& order,
                               const std::function<nlohmann::ordered_json(const std::string&, const json&)>& child) {
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    for (const char* k : order) {
        auto it = v.find(k);
        if (it != v.end()) out[k] = child(k, *it);
    }
    for (auto it = v.begin(); it != v.end(); ++it) {
        bool listed = false;
        for (const char* k : order) listed = listed || it.key() == k;
        if (!listed) out[it.key()] = child(it.key(), it.value());
    }
    return out;
}

nlohmann::ordered_json plain(const json& v) { return nlohmann::ordered_json::parse(v.dump()); }

nlohmann::ordered_json leaf(const std::string&, const json& v) {
    if (v.is_structured()) return plain(v);
    nlohmann::ordered_json o;
    switch (v.type()) {
        case json::value_t::null: o = nullptr; break;
        case json::value_t::boolean: o = v.get<bool>(); break;
        case json::value_t::number_integer: o = v.get<long long>(); break;
        case json::value_t::number_unsigned: o = v.get<unsigned long long>(); break;
        case json::value_t::number_float: o = v.get<double>(); break;
        case json::value_t::string: o = v.get<std::string>(); break;
        default: o = plain(v);
    }
    return o;
}

nlohmann::ordered_json list_of(const json& arr, const std::function<nlohmann::ordered_json(const json&)>& item) {
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    if (arr.is_array())
        for (const json& x : arr) out.push_back(item(x));
    return out;
}
}  // namespace

std::string liveview_dumps(const json& p) {
    if (!p.is_object()) return dumps(p);
    auto point = [](const json& x) { return x.is_object() ? ordered(x, {"x", "y"}, leaf) : plain(x); };
    auto rule = [](const json& r) {
        return r.is_object() ? ordered(r, {"rule_id", "type", "zone", "line", "dwell_s", "dir"}, leaf) : plain(r);
    };
    auto box = [&](const json& b) {
        return b.is_object()
                   ? ordered(b, {"x", "y", "w", "h", "label", "confidence", "class_id", "color", "track_id", "identity", "rules", "attrs"},
                             [&](const std::string& k, const json& v) -> nlohmann::ordered_json {
                                 if (k == "identity" && v.is_object())
                                     return ordered(v, {"status", "category", "employee_id", "name"}, leaf);
                                 if (k == "rules") return list_of(v, rule);
                                 if (k == "attrs" && v.is_object()) return ordered(v, {"brand", "color", "seat", "pending"}, leaf);
                                 return leaf(k, v);
                             })
                   : plain(b);
    };
    auto shape = [&](const json& s) {
        return s.is_object() ? ordered(s, {"points", "label", "color", "rule_id", "type"},
                                       [&](const std::string& k, const json& v) {
                                           return k == "points" ? list_of(v, point) : leaf(k, v);
                                       })
                             : plain(s);
    };
    auto text = [](const json& t) { return t.is_object() ? ordered(t, {"x", "y", "text", "color", "bgColor"}, leaf) : plain(t); };
    auto counter = [&](const json& c) {
        return c.is_object() ? ordered(c, {"rule_id", "type", "name", "anchor", "values", "classes"},
                                       [&](const std::string& k, const json& v) { return k == "anchor" ? point(v) : leaf(k, v); })
                             : plain(c);
    };
    nlohmann::ordered_json out = ordered(
        p, {"camera_id", "timestamp", "event_type", "bounding_boxes", "polygons", "texts", "labels", "alert", "counters"},
        [&](const std::string& k, const json& v) -> nlohmann::ordered_json {
            if (k == "bounding_boxes") return list_of(v, box);
            if (k == "polygons") return list_of(v, shape);
            if (k == "texts") return list_of(v, text);
            if (k == "counters") return list_of(v, counter);
            return leaf(k, v);
        });
    return out.dump(-1, ' ', false, json::error_handler_t::replace);
}

json camera_key(const std::string& cid) {
    bool digits = !cid.empty();
    for (char c : cid) digits = digits && c >= '0' && c <= '9';
    if (digits && cid.size() < 18) return std::stoll(cid);
    return cid;
}

std::optional<json> LiveView::build(const Boxes& msg, const CameraRules* rules, std::optional<double> now_in,
                                    std::vector<const Obj*>* shown_out) {
    double now = now_in ? *now_in : mono_s();
    const std::string& cam = msg.cam;
    auto& confirmed = confirmed_[cam];
    std::vector<const Obj*> shown;
    for (const Obj& o : msg.objs) {
        if (rules && rules->hidden(o)) continue;  // centre outside the zones of its functions
        // a held box (the tracker's prediction) only bridges a track already shown from a detection: a track that
        // first appears held was never seen as drawn (a one-frame phantom, no image to cut for it)
        const bool shows = o.held ? confirmed.count(o.key()) > 0 : (o.conf >= min_conf || confirmed.count(o.key()));
        if (shows) {
            confirmed[o.key()] = now;
            shown.push_back(&o);
        }
    }
    for (auto it = confirmed.begin(); it != confirmed.end();) {
        if (now - it->second > 5.0)
            it = confirmed.erase(it);
        else
            ++it;
    }
    if (shown_out) *shown_out = shown;
    std::set<TrackKey> violating = rules ? rules->violating() : std::set<TrackKey>{};
    bool alert = false;
    for (const Obj* o : shown) alert = alert || violating.count(o->key());
    bool empty = shown.empty();
    auto li = last_.find(cam);
    double last = li == last_.end() ? -1e9 : li->second;
    bool was_empty = was_empty_.count(cam) ? was_empty_[cam] : false;
    if (!alert && now - last < interval_s && !(empty && !was_empty)) return std::nullopt;
    last_[cam] = now;
    was_empty_[cam] = empty;
    json boxes = json::array();
    for (const Obj* o : shown) {
        bool bad = violating.count(o->key()) > 0;
        std::pair<std::string, std::optional<std::string>> disp =
            rules ? rules->display(*o) : std::make_pair(class_label(o->cls), std::optional<std::string>());
        auto ci = CLASS_COLORS.find(o->cls);
        if (bad && disp.second && rules && rules->face_colour_wins(*o)) bad = false;
        std::string color = bad ? ALERT_COLOR : (disp.second ? *disp.second : (ci != CLASS_COLORS.end() ? ci->second : "#a855f7"));
        auto idi = CLASS_IDS.find(o->cls);
        json box = {{"x", py_round(o->x, 5)},
                    {"y", py_round(o->y, 5)},
                    {"w", py_round(o->w, 5)},
                    {"h", py_round(o->h, 5)},
                    {"label", disp.first},
                    {"confidence", py_round(o->conf, 3)},
                    {"class_id", idi != CLASS_IDS.end() ? idi->second : 99},
                    {"color", color},
                    {"track_id", o->track}};
        const json* ident = (rules && !rules->face_rules.empty()) ? rules->identity(*o) : nullptr;
        if (ident) {  // for the web: status known|stranger, category staff|vip|blacklist, employee id
            json id = json::object();
            for (const char* k : {"status", "category", "employee_id", "name"}) {
                json v = get_or_null(*ident, k);
                if (py_truthy(v)) id[k] = v;
            }
            box["identity"] = id;
        }
        if (rules) {  // the functions concerning the box (Nx "Function" / "Zone" / "Line"; the web ignores it)
            json concerns = rules->concerns(*o);
            if (!concerns.empty()) box["rules"] = std::move(concerns);
            // the vehicle's brand / colour / seats once known (Nx Vehicle "Brand" / "Color" / "Type"), {"pending": true} while a
            // young car may still get them
            json attrs = rules->box_attrs(*o);
            if (attrs.is_object()) box["attrs"] = std::move(attrs);
        }
        boxes.push_back(box);
    }
    json texts = json::array();
    if (rules) {
        auto ts = rules->texts();
        for (size_t i = 0; i < ts.size(); ++i)
            texts.push_back({{"x", 0.01}, {"y", 0.05 + 0.05 * static_cast<double>(i)}, {"text", ts[i]},
                             {"color", "#ffffff"}, {"bgColor", "#00000099"}});
    }
    std::set<std::string> labels;
    for (const Obj* o : shown) labels.insert(o->cls);
    json out = {{"camera_id", camera_key(cam)},
                {"timestamp", static_cast<double>(msg.ts) / 1000.0},
                {"event_type", "aibox"},
                {"bounding_boxes", boxes},
                {"polygons", rules ? rules->shapes() : json::array()},
                {"texts", texts},
                {"labels", labels},
                {"alert", alert}};
    // counters: only cameras with counting functions, only when changed or counters_period_s since the last ones
    json counters = rules ? rules->counters() : json::array();
    if (!counters.empty()) {
        auto ci = counters_last_.find(cam);
        if (ci == counters_last_.end() || ci->second.second != counters || now - ci->second.first >= counters_period_s) {
            counters_last_[cam] = {now, counters};
            out["counters"] = std::move(counters);
        }
    } else {
        counters_last_.erase(cam);
    }
    return out;
}

}  // namespace aibox
