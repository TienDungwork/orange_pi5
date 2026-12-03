#include "vms/vms_encode.hpp"

#include <map>

namespace aibox::vms {

std::string event_time(const std::string& occurred_at) {
    std::string t = occurred_at;
    if (ends_with(t, "Z")) t.pop_back();
    const auto dot = t.find('.');
    std::string frac = dot == std::string::npos ? "" : t.substr(dot + 1);
    if (dot != std::string::npos) t.resize(dot);
    frac.resize(6, '0');
    return t + "." + frac + "+00:00";
}

std::pair<std::string, std::string> image_categories(const RuleRef& ref) {
    return {module_category(ref.module), ref.module == "PLATE" ? "plate" : module_category(ref.module)};
}

static json org_value(const std::string& org) {
    if (org.empty()) return nullptr;
    for (char c : org)
        if (c < '0' || c > '9') return org;
    return std::stoll(org);
}

static json opt(const json& v) { return v.is_null() || (v.is_string() && v.get_ref<const std::string&>().empty()) ? json() : v; }

static std::string entity_of(const std::string& cls) {
    if (cls == "person" || cls == "head" || cls == "face") return "PERSON";
    if (cls == "fire") return "FIRE";
    if (cls == "smoke") return "SMOKE";
    return "VEHICLE";
}

static json plate_body(const json& extra, const ImageKeys& keys) {
    const json text = opt(get_or_null(extra, "plate"));
    const json crop = keys.crop && !keys.crop->empty() ? json(*keys.crop) : json();
    json lp = {{"text", text},
               {"status", text.is_null() ? "NOT_DETECTED" : "DETECTED"},
               {"plate_color", text.is_null() ? json() : opt(get_or_null(extra, "plate_color"))},
               {"image", crop},
               {"crop_url", crop}};
    json vehicle = {{"license_plate", lp},
                    {"vehicle_type", opt(get_or_null(extra, "vehicle_type"))},
                    {"car_type", nullptr},
                    {"manufacturer", opt(get_or_null(extra, "manufacturer"))},
                    {"color", opt(get_or_null(extra, "color"))},
                    {"total_number_of_seats", opt(get_or_null(extra, "total_number_of_seats"))}};
    json payload = {{"direction", opt(get_or_null(extra, "direction"))}};
    const json code = get_or_null(extra, "violation_type_code");
    if (py_truthy(code)) {
        payload["violation_type_code"] = code;
        json evd = get_or_null(extra, "violation_evidence");
        payload["violation_evidence"] = evd.is_object() ? evd : json::object();
    }
    payload["vehicle"] = vehicle;
    return payload;
}

std::optional<VmsMessage> encode_event(const json& payload, const RuleRef& ref, const std::string& organization_id,
                                       const ImageKeys& keys) {
    const json details = get_or_null(payload, "details");
    const json extra_v = get_or_null(details, "extra");
    const json extra = extra_v.is_object() ? extra_v : json::object();
    const std::string cls = py_truthy(get_or_null(details, "class")) ? py_str(details["class"]) : "";
    const json conf = get_or_null(details, "confidence");
    const std::string when = event_time(py_str(get_or_null(payload, "occurred_at")));
    json b = {{"ai_modules", ref.module},
              {"camera_id", ref.camera_vms_id},
              {"camera_code", ref.camera_code},
              {"organization_id", org_value(organization_id)},
              {"event_time", when}};
    const json snapshot = keys.snapshot;
    const std::string m = ref.module;
    if (m == "PLATE") {
        b["entity_type"] = "VEHICLE";
        b["snapshot_url"] = snapshot;
        const json crop = keys.crop && !keys.crop->empty() ? json(*keys.crop) : json();
        b["plate_crop_url"] = crop;
        b["payload"] = plate_body(extra, keys);
    } else if (m == "ZONE") {
        const std::string ent = entity_of(cls);
        b["entity_type"] = ent;
        b["count"] = 1;
        if (ent == "PERSON") {
            b["person_name"] = "Người lạ";
            b["person_identity"] = "UNKNOWN";
        } else {
            b["license_plate"] = nullptr;
        }
        b["payload"] = {{"zone_id", ref.zone_code.empty() ? json() : json(ref.zone_code)},
                        {"zone_name", opt(ref.zone_name)},
                        {"direction", "IN"},
                        {"dwell_s", opt(get_or_null(extra, "dwell_s"))}};
        b["snapshot_url"] = snapshot;
    } else if (m == "CROWD_DETECTION" || m == "FALL_DETECTION") {
        const bool crowd = m == "CROWD_DETECTION";
        b["submodule_code"] = m;
        b["entity_type"] = "PERSON";
        b["event_type"] = m;
        b["severity"] = "HIGH";
        b["confidence"] = conf;
        json p = {{"type", crowd ? "CROWD_THRESHOLD_EXCEEDED" : "FALL"}};
        if (crowd) {
            p["person_count"] = opt(get_or_null(extra, "count"));
            p["threshold"] = opt(get_or_null(extra, "max_count"));
        }
        p["zone_id"] = ref.zone_id.empty() ? json() : json(ref.zone_id);  // docs: the ai_zone UUID
        p["zone_name"] = opt(ref.zone_name);
        b["payload"] = p;
        b["snapshot_url"] = snapshot;
    } else if (m == "FIRE") {
        b["entity_type"] = cls == "smoke" ? "SMOKE" : "FIRE";
        b["payload"] = {{"alert_level", "HIGH"}, {"confidence", conf}, {"zone_name", opt(ref.zone_name)}};
        b["snapshot_url"] = snapshot;
    } else if (m == "FOOTFALL") {
        const std::string d = py_str(get_or_null(extra, "direction"));
        const bool in = !ref.in_direction.empty() && d == ref.in_direction;
        const json ab = get_or_null(extra, "count_a_to_b"), ba = get_or_null(extra, "count_b_to_a");
        const bool in_is_ab = ref.in_direction != "b_to_a";
        b["entity_type"] = entity_of(cls.empty() ? "person" : cls);
        const json track = get_or_null(details, "track_id");
        b["entity_id"] = track.is_null() ? json() : json("track_" + py_str(track));
        b["payload"] = {{"zone_id", opt(ref.zone_code)},
                        {"zone_name", opt(ref.zone_name)},
                        {"direction", in ? "IN" : "OUT"},
                        {"count", {{"in", in_is_ab ? ab : ba}, {"out", in_is_ab ? ba : ab}}},
                        {"confidence", conf}};
        b["snapshot_url"] = snapshot;
    } else {
        return std::nullopt;
    }
    return VmsMessage{"smart_vms/ai_events/" + m, b};
}

json midpoint_bbox(const json& prev_body, const json& body) {
    std::map<std::string, json> prev;
    for (const json& d : get_or_null(prev_body, "detections"))
        if (d.is_object()) prev[py_str(get_or_null(d, "id"))] = d.value("bbox", json());
    json out = body;
    json dets = json::array();
    for (const json& d : get_or_null(body, "detections")) {
        json m = d;
        auto it = prev.find(py_str(get_or_null(d, "id")));
        if (it != prev.end() && it->second.is_array() && it->second.size() == 4 && d.value("bbox", json()).size() == 4)
            for (size_t i = 0; i < 4; ++i)
                m["bbox"][i] = py_round((it->second[i].get<double>() + d["bbox"][i].get<double>()) / 2, 5);
        dets.push_back(m);
    }
    out["detections"] = dets;
    const json a = get_or_null(prev_body, "timestamp"), b = get_or_null(body, "timestamp");
    if (a.is_number() && b.is_number()) out["timestamp"] = (a.get<double>() + b.get<double>()) / 2;
    return out;
}

json BboxSmoother::apply(const json& boxes, double t) {
    constexpr double ALPHA = 0.5, BETA = ALPHA * ALPHA / (2 - ALPHA), SIZE_ALPHA = 0.4;
    constexpr int MAX_COAST = 3;
    json out = json::array();
    std::map<long long, bool> seen;
    auto emit = [&](const Track& tr) {
        json b = tr.box;
        b["x"] = py_round(tr.cx - tr.w / 2, 5);
        b["y"] = py_round(tr.cy - tr.h / 2, 5);
        b["w"] = py_round(tr.w, 5);
        b["h"] = py_round(tr.h, 5);
        out.push_back(b);
    };
    if (boxes.is_array())
        for (const json& b : boxes) {
            const json tid = get_or_null(b, "track_id");
            if (!b.is_object() || !tid.is_number_integer() || tid.get<long long>() < 0) {
                out.push_back(b);  // untracked: as is
                continue;
            }
            const long long id = tid.get<long long>();
            const double w = b.value("w", 0.0), h = b.value("h", 0.0);
            const double mx = b.value("x", 0.0) + w / 2, my = b.value("y", 0.0) + h / 2;
            seen[id] = true;
            auto it = tracks_.find(id);
            const double dt = it == tracks_.end() ? 0 : t - it->second.t;
            if (it == tracks_.end() || dt <= 0 || dt > 1.0) {
                tracks_[id] = Track{mx, my, w, h, 0, 0, t, 0, b};
            } else {
                Track& tr = it->second;
                const double px = tr.cx + tr.vx * dt, py = tr.cy + tr.vy * dt;
                const double rx = mx - px, ry = my - py;
                tr.cx = px + ALPHA * rx, tr.cy = py + ALPHA * ry;
                tr.vx += BETA / dt * rx, tr.vy += BETA / dt * ry;
                tr.w += SIZE_ALPHA * (w - tr.w), tr.h += SIZE_ALPHA * (h - tr.h);
                tr.t = t, tr.missed = 0, tr.box = b;
            }
            emit(tracks_[id]);
        }
    for (auto it = tracks_.begin(); it != tracks_.end();) {
        Track& tr = it->second;
        if (seen.count(it->first)) {
            ++it;
            continue;
        }
        const double dt = t - tr.t;
        if (++tr.missed > MAX_COAST || dt > 1.0 || dt <= 0) {
            it = tracks_.erase(it);
            continue;
        }
        tr.cx += tr.vx * dt, tr.cy += tr.vy * dt, tr.t = t;
        emit(tr);
        ++it;
    }
    return out;
}

static std::string vn_class(const std::string& cls) {
    static const std::map<std::string, std::string> vn = {
        {"car", "Ô tô"}, {"motorbike", "Xe máy"}, {"bus", "Xe khách"}, {"truck", "Xe tải"}, {"person", "Người"},
        {"fire", "Lửa"}, {"smoke", "Khói"}};
    auto it = vn.find(cls);
    return it == vn.end() ? cls : it->second;
}

static std::string class_name(int id) {
    static const char* names[] = {"person", "bicycle", "car", "motorbike", "bus", "truck", "fire", "smoke", "face", "plate"};
    return id >= 0 && id < 10 ? names[id] : "object";
}

static bool inside(double px, double py, const json& poly) {
    bool in = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        auto xy = [](const json& p) -> std::pair<double, double> {
            if (p.is_array()) return {p[0].get<double>(), p[1].get<double>()};
            return {p.value("x", 0.0), p.value("y", 0.0)};
        };
        auto [xi, yi] = xy(poly[i]);
        auto [xj, yj] = xy(poly[j]);
        if ((yi > py) != (yj > py) && px < (xj - xi) * (py - yi) / (yj - yi) + xi) in = !in;
    }
    return in;
}

VmsMessage encode_bbox(const json& liveview, const VmsCamera& cam, const std::string& organization_id) {
    const bool zoned = cam.plate_polygon.is_array() && cam.plate_polygon.size() >= 3;
    json dets = json::array();
    for (const json& b : get_or_null(liveview, "bounding_boxes")) {
        if (!b.is_object()) continue;
        const double x = b.value("x", 0.0), y = b.value("y", 0.0), w = b.value("w", 0.0), h = b.value("h", 0.0);
        if (zoned && !inside(x + w / 2, y + h - 0.12 * h, cam.plate_polygon)) continue;
        const json cid = get_or_null(b, "class_id");
        const std::string cls = class_name(cid.is_number() ? cid.get<int>() : -1);
        const json track = get_or_null(b, "track_id");
        const std::string label = py_truthy(get_or_null(b, "label")) ? py_str(b["label"]) : vn_class(cls);
        json d = {{"id", "obj_" + py_str(track)},
                  {"track_id", track},
                  {"class", vn_class(cls)},
                  {"label", label},
                  {"confidence", get_or_null(b, "confidence")},
                  {"color", py_truthy(get_or_null(b, "color")) ? b["color"] : json("#22c55e")},
                  {"bbox", {py_round(x, 5), py_round(y, 5), py_round(x + w, 5), py_round(y + h, 5)}}};
        dets.push_back(d);
    }
    json body = {{"camera_code", cam.code},
                 {"camera_id", cam.id},
                 {"organization_id", org_value(organization_id)},
                 {"ai_modules", cam.modules.empty() ? json() : json(cam.modules[0])},
                 {"timestamp", get_or_null(liveview, "timestamp")},
                 {"detections", dets}};
    return {"smart_vms/ai/bbox/" + cam.code, body};
}

}  // namespace aibox::vms
