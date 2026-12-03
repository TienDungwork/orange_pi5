#include "registry.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <set>

#include "analytics.hpp"
#include "base.hpp"
#include "counting.hpp"
#include "face.hpp"
#include "people.hpp"
#include "plates.hpp"
#include "traffic.hpp"
#include "vehicle_aioc.hpp"
#include "zone.hpp"

namespace aibox {

static const char* LOGN = "aibox.rules";

template <class T>
static std::function<std::unique_ptr<Rule>(const json&, std::shared_ptr<RuleContext>)> make() {
    return [](const json& r, std::shared_ptr<RuleContext> ctx) -> std::unique_ptr<Rule> {
        return std::make_unique<T>(r, std::move(ctx));
    };
}

static std::vector<RuleTypeInfo> build_catalog() {
    const std::vector<std::string> P = {"person"};
    const std::vector<std::string> FACE = {"person", "head"};
    const std::vector<std::string> V = {"car", "motorbike"};  // vehicle_det classes (buses / trucks are "car")
    const std::pair<int, int> HD{1920, 1080};
    std::vector<RuleTypeInfo> t;
    auto add = [&](RuleTypeInfo i) { t.push_back(std::move(i)); };
    // type, event_type, title, severity, default_classes, default_confidence, default_cooldown_s, zone_required,
    // per_object (values from the Python classes; see runner/aibox_runner/rules)
    add({"intrusion", "intrusion", "Xâm nhập vùng cấm", "warning", P, 0.5, 30.0, true, true});
    add({"crowd_count", "crowd", "Vượt số người cho phép", "warning", P, 0.5, 30.0, true, false});
    add({"line_cross", "line_cross", "Vượt line", "info", P, 0.5, 5.0, false, true});
    add({"loitering", "loitering", "Lảng vảng", "warning", P, 0.5, 30.0, true, true});
    add({"vehicle_detect", "vehicle", "Phát hiện xe trong vùng", "info", V, 0.5, 30.0, true, true});
    add({"illegal_parking", "illegal_parking", "Đỗ xe trái phép", "warning", {"car"}, 0.5, 30.0, true, true});
    {
        RuleTypeInfo i{"face_recognition", "face", "Nhận diện khuôn mặt", "info", FACE, 0.5, 30.0, false, true};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::Face;
        i.factory = make<FaceRecognition>();
        add(i);
    }
    {
        RuleTypeInfo i{"plate_recognition", "plate", "Nhận diện biển số", "info", V, 0.4, 30.0, false, false};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::ClassesPlate;
        i.zone_read_interval_s = 0.15;
        // config.logic "aioc" (or env AIBOX_VEHICLE_LOGIC=aioc): the vehicle-deepstream server_aioc logic
        // (vehicle_aioc.hpp); otherwise the original plate rule
        i.factory = [](const json& r, std::shared_ptr<RuleContext> ctx) -> std::unique_ptr<Rule> {
            if (aioc_logic(get_or_null(r, "config"))) return std::make_unique<AiocPlate>(r, std::move(ctx));
            return std::make_unique<PlateRecognition>(r, std::move(ctx));
        };
        add(i);
    }
    {
        RuleTypeInfo i{"fire_smoke", "fire_smoke", "Phát hiện cháy / khói", "critical", {"fire", "smoke"}, 0.4, 60.0, false, false};
        i.requires_kind = RequiresKind::FireSmoke;
        add(i);
    }
    add({"staff_absent", "staff_absent", "Vắng mặt tại vị trí", "warning", P, 0.5, 30.0, true, false});
    {
        RuleTypeInfo i{"face_attendance", "attendance", "Điểm danh", "info", FACE, 0.5, 0.0, false, true};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::Face;
        i.factory = make<FaceAttendance>();
        add(i);
    }
    {
        RuleTypeInfo i{"unauthorized_person", "unauthorized", "Người không được phép vào vùng", "warning", FACE, 0.5, 5.0,
                       true, true};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::Face;
        i.factory = make<UnauthorizedPerson>();
        add(i);
    }
    {
        RuleTypeInfo i{"vehicle_access", "vehicle_access", "Xe ra/vào", "info", V, 0.4, 0.0, false, false};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::ClassesPlate;
        i.zone_read_interval_s = 0.15;
        add(i);
    }
    {
        RuleTypeInfo i{"speed", "speeding", "Vượt tốc độ", "warning", V, 0.4, 0.0, true, true};
        i.requires_kind = RequiresKind::ClassesMaybePlate;
        add(i);
    }
    add({"parking_occupancy", "parking_status", "Bãi đỗ đã đầy", "info", {"car"}, 0.4, 0.0, true, false});
    add({"queue", "queue", "Hàng chờ quá dài", "warning", P, 0.5, 300.0, true, false});
    add({"person_down", "person_down", "Phát hiện người ngã", "critical", P, 0.35, 60.0, false, true});
    {
        RuleTypeInfo i{"tailgating", "tailgating", "Đi theo đuôi", "warning", FACE, 0.5, 0.0, false, true};
        i.auto_fps_max = 20.0;
        i.decode_snap = HD;
        i.requires_kind = RequiresKind::Face;
        add(i);
    }
    add({"heatmap", "heatmap", "Bản đồ nhiệt", "info", P, 0.4, 30.0, false, false});
    // vehicle-deepstream server_aioc functions (vehicle_aioc.hpp): one per-camera module with the aioc plate rule
    {
        RuleTypeInfo i{"direction_line", "direction", "Hướng vào / ra", "info", V, 0.4, 0.0, false, true};
        i.factory = make<AiocDirectionLine>();
        add(i);
    }
    {
        RuleTypeInfo i{"wrong_way", "wrong_way", "Đi ngược chiều", "warning", V, 0.4, 0.0, false, true};
        i.factory = make<AiocWrongWay>();
        add(i);
    }
    for (const char* vt : {"no_helmet", "overload_passenger"}) {
        const bool nh = std::string(vt) == "no_helmet";
        RuleTypeInfo i{vt, vt, nh ? "Không đội mũ bảo hiểm" : "Chở quá số người quy định", "warning", {"motorbike"}, 0.4,
                       0.0, false, true};
        i.requires_kind = RequiresKind::Helmet;
        i.optional_requires = {"bike:filter"};
        i.factory = [vt](const json& r, std::shared_ptr<RuleContext> ctx) -> std::unique_ptr<Rule> {
            return std::make_unique<AiocHelmet>(r, std::move(ctx), vt);
        };
        add(i);
    }
    // the non-face rule types (C3, ported from C2's work on the runner's rules)
    const std::map<std::string, std::function<std::unique_ptr<Rule>(const json&, std::shared_ptr<RuleContext>)>> more = {
        {"intrusion", make<Intrusion>()},           {"crowd_count", make<CrowdCount>()},
        {"line_cross", make<LineCross>()},          {"loitering", make<Loitering>()},
        {"vehicle_detect", make<VehicleDetect>()},  {"illegal_parking", make<IllegalParking>()},
        {"plate_recognition", make<PlateRecognition>()}, {"fire_smoke", make<FireSmoke>()},
        {"staff_absent", make<StaffAbsent>()},      {"vehicle_access", make<VehicleAccess>()},
        {"speed", make<SpeedZone>()},               {"parking_occupancy", make<ParkingOccupancy>()},
        {"queue", make<QueueMonitor>()},            {"person_down", make<PersonDown>()},
        {"tailgating", make<Tailgating>()},         {"heatmap", make<Heatmap>()}};
    for (auto& i : t) {
        auto it = more.find(i.type);
        if (it != more.end() && !i.factory) i.factory = it->second;
    }
    return t;
}

const std::vector<RuleTypeInfo>& rule_types() {
    static const std::vector<RuleTypeInfo> catalog = build_catalog();
    return catalog;
}

const RuleTypeInfo* rule_type(const std::string& type) {
    for (const auto& i : rule_types())
        if (i.type == type) return &i;
    return nullptr;
}

std::vector<std::string> normalize_classes(const std::vector<std::string>& classes) {
    std::vector<std::string> out;
    for (std::string c : classes) {
        if (c == "bus" || c == "truck") c = "car";  // vehicle_det: one "car" class (o to: cars, vans, buses, trucks)
        if (c == "bicycle" || c.empty()) continue;   // no model detects bicycles any more
        if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
    }
    return out;
}

std::vector<std::string> config_classes(const RuleTypeInfo& info, const json& cfg) {
    std::vector<std::string> raw;
    json c = get_or_null(cfg, "classes");
    if (c.is_array())
        for (const json& x : c) raw.push_back(py_str(x));
    auto out = normalize_classes(raw);
    return out.empty() ? info.default_classes : out;
}

std::vector<std::string> normalize_requires(const std::vector<std::string>& reqs) {
    std::vector<std::string> out;
    for (const auto& r : reqs) {
        std::vector<std::string> alts;
        size_t i = 0;
        for (;;) {  // "a|b": each alternative on its own
            size_t j = r.find('|', i);
            std::string a = strip(r.substr(i, j == std::string::npos ? std::string::npos : j - i));
            if (a == "detect:vehicle") a.clear();  // the old "vehicle_det first" marker: vehicle_det is the only one now
            if (starts_with(a, "detect:")) {
                auto cls = normalize_classes({a.substr(7)});
                a = cls.empty() ? std::string() : "detect:" + cls[0];
            }
            if (!a.empty() && std::find(alts.begin(), alts.end(), a) == alts.end()) alts.push_back(a);
            if (j == std::string::npos) break;
            i = j + 1;
        }
        std::string joined;
        for (const auto& a : alts) joined += (joined.empty() ? "" : "|") + a;
        if (!joined.empty() && std::find(out.begin(), out.end(), joined) == out.end()) out.push_back(joined);
    }
    return out;
}

std::vector<std::string> requires_for(const RuleTypeInfo& info, const json& cfg) {
    auto classes = [&] {
        std::vector<std::string> out;
        for (const auto& x : config_classes(info, cfg)) out.push_back("detect:" + x);
        return out;
    };
    switch (info.requires_kind) {
        case RequiresKind::Face: return {"detect:head|detect:person", "face:detect", "face:embed"};
        case RequiresKind::FireSmoke: return {"detect:fire", "detect:smoke"};
        case RequiresKind::Helmet: return {"detect:motorbike", "helmet:detect"};
        case RequiresKind::ClassesPlate: {
            auto r = classes();
            r.push_back("plate:detect");
            r.push_back("plate:read");
            return r;
        }
        case RequiresKind::ClassesMaybePlate: {
            auto r = classes();
            if (py_truthy(get_or_null(cfg, "read_plate"))) {
                r.push_back("plate:detect");
                r.push_back("plate:read");
            }
            return r;
        }
        default: return classes();
    }
}

static json rule_cfg(const json& rule) {
    json c = get_or_null(rule, "config");
    return c.is_object() ? c : json::object();
}

std::vector<std::string> rule_requires(const json& rule) {
    const RuleTypeInfo* info = rule_type(py_str(get_or_null(rule, "type")));
    json cfg = rule_cfg(rule);
    json cls = get_or_null(cfg, "classes");
    if (info && cls.is_array() && !cls.empty()) return normalize_requires(requires_for(*info, cfg));
    json req = get_or_null(rule, "requires");
    if (req.is_array() && !req.empty()) {
        std::vector<std::string> out;
        for (const json& r : req) out.push_back(py_str(r));
        return normalize_requires(out);  // an older API may still send detect:vehicle|... / bus / truck
    }
    return info ? normalize_requires(requires_for(*info, cfg)) : std::vector<std::string>{};
}

bool uses_vehicle_attrs(const RuleTypeInfo& info, const json& cfg) {
    // functions whose events are about one object (per_object) or one vehicle (the plate readers): not the scene-wide
    // counts (parking_occupancy, crowd_count, queue...) nor the motorbike-only configs (the model reads cars)
    if (!info.per_object && info.requires_kind != RequiresKind::ClassesPlate) return false;
    auto cls = config_classes(info, cfg);
    return std::find(cls.begin(), cls.end(), "car") != cls.end();
}

std::vector<std::string> rule_optional(const json& rule) {
    const RuleTypeInfo* info = rule_type(py_str(get_or_null(rule, "type")));
    if (!info) return {};
    std::vector<std::string> out = info->optional_requires;
    if (uses_vehicle_attrs(*info, rule_cfg(rule)) && std::find(out.begin(), out.end(), "vehicle:attr") == out.end())
        out.push_back("vehicle:attr");
    return out;
}

std::optional<double> plate_interval_for(const RuleTypeInfo& info, const json& cfg) {
    if (!info.zone_read_interval_s) return std::nullopt;
    if (info.type == "plate_recognition" && aioc_logic(cfg)) {
        // aioc: one read per in-zone vehicle every read_interval_s (default 0.25 s: 2 detector frames at 10 fps;
        // the reference reads every inferred frame, which overflowed the plate crop queue on pi5). 25 reads take
        // ~6 s in the zone, so the vote still gets most of its reads.
        auto v = py_float(get_or_null(cfg, "read_interval_s"));
        return std::clamp(v && std::isfinite(*v) ? *v : 0.25, 0.1, 2.0);
    }
    return polygon_or_none(get_or_null(cfg, "polygon")) ? info.zone_read_interval_s : std::nullopt;
}

std::unique_ptr<Rule> build_rule(const json& rule, std::shared_ptr<RuleContext> ctx) {
    std::string type = py_str(get_or_null(rule, "type"));
    const RuleTypeInfo* info = rule_type(type);
    if (!info) {
        LOGW(LOGN, "rule %s: unknown type '%s' (ignored)", py_str(get_or_null(rule, "id")).c_str(), type.c_str());
        return nullptr;
    }
    if (!info->factory) {
        static std::mutex mu;
        static std::set<std::string> warned;
        std::string rid = py_str(get_or_null(rule, "id"));
        std::lock_guard<std::mutex> lk(mu);
        if (warned.insert(rid).second)
            LOGW(LOGN, "rule %s: type '%s' is not implemented in aibox-core yet (C2); planned, not run", rid.c_str(),
                 type.c_str());
        return nullptr;
    }
    return info->factory(rule, std::move(ctx));
}

}  // namespace aibox
