#include "vms/vms_config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <tuple>

namespace aibox::vms {

static const char* LOGN = "aibox.vms";

// ------------------------------------------------------------------ settings
static std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s + ",") {
        if (c == ',' || c == ' ' || c == ';') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    return out;
}

VmsSettings VmsSettings::from_env(const std::map<std::string, std::string>& env) {
    auto get = [&](const char* k) -> std::optional<std::string> {
        auto it = env.find(k);
        if (it == env.end() || it->second.empty()) return std::nullopt;
        return it->second;
    };
    auto num = [&](const char* k, double def) {
        auto v = get(k);
        if (!v) return def;
        try {
            return std::stod(*v);
        } catch (const std::exception&) {
            LOGW(LOGN, "%s=%s is not a number, using %g", k, v->c_str(), def);
            return def;
        }
    };
    auto flag = [&](const char* k, bool def) {
        auto v = get(k);
        if (!v) return def;
        std::string l = *v;
        for (char& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return l == "1" || l == "true" || l == "yes" || l == "on";
    };
    VmsSettings s;
    s.mqtt_host = get("VMS_MQTT_HOST").value_or(s.mqtt_host);
    s.mqtt_port = static_cast<int>(num("VMS_MQTT_PORT", s.mqtt_port));
    s.mqtt_user = get("VMS_MQTT_USER");
    s.mqtt_pass = get("VMS_MQTT_PASS");
    s.client_id = get("VMS_CLIENT_ID").value_or("");
    s.organization_id = get("VMS_ORG_ID").value_or("");
    s.zone_ids = split_list(get("VMS_ZONE_IDS").value_or(""));
    s.s3_endpoint = get("VMS_S3_ENDPOINT").value_or(s.s3_endpoint);
    s.s3_bucket = get("VMS_S3_BUCKET").value_or(s.s3_bucket);
    s.s3_region = get("VMS_S3_REGION").value_or(s.s3_region);
    s.s3_access_key = get("VMS_S3_ACCESS_KEY").value_or("");
    s.s3_secret_key = get("VMS_S3_SECRET_KEY").value_or("");
    s.send_mode = static_cast<int>(num("VMS_SEND_MODE", s.send_mode));
    s.require_mqtt_config = flag("VMS_REQUIRE_MQTT_CONFIG", s.require_mqtt_config);
    s.bbox_fps = std::max(1.0, num("VMS_BBOX_FPS", s.bbox_fps));
    s.bbox_max_delay_s = std::clamp(num("VMS_BBOX_MAX_DELAY_MS", s.bbox_max_delay_s * 1000) / 1000, 0.0, 2.0);
    s.dry_run = flag("VMS_DRY_RUN", false);
    s.base_config = get("VMS_BASE_CONFIG").value_or("/etc/aibox/central/base.json");
    // Prefer VMS_RTSP_HOST; fall back to DS_RTSP_HOST (sample_mqtt) then the MQTT broker host.
    s.rtsp_host = get("VMS_RTSP_HOST").value_or(get("DS_RTSP_HOST").value_or(s.mqtt_host));
    return s;
}

// ------------------------------------------------------------------ modules
static std::string upper_trim(const std::string& s) {
    std::string out = strip(s);
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}

std::string canonical_module(const std::string& code) {
    static const std::map<std::string, std::string> alias = {
        {"PLATE", "PLATE"},       {"ANPR", "PLATE"},         {"LPR", "PLATE"},
        {"PLATE_RECOGNITION", "PLATE"}, {"ITS", "PLATE"},    {"TRAFFIC", "PLATE"},
        {"ZONE", "ZONE"},         {"INTRUSION", "ZONE"},     {"VIRTUAL_FENCE", "ZONE"},
        {"VIRTUAL-FENCE", "ZONE"}, {"CROWD_DETECTION", "CROWD_DETECTION"}, {"CROWD", "CROWD_DETECTION"},
        {"FIRE", "FIRE"},         {"FIRESMOKE", "FIRE"},     {"FIRE_SMOKE", "FIRE"},
        {"SMOKE", "FIRE"},        {"FOOTFALL", "FOOTFALL"},  {"FALL_DETECTION", "FALL_DETECTION"}};
    auto it = alias.find(upper_trim(code));
    return it == alias.end() ? "" : it->second;
}

const std::vector<std::string>& served_modules() {
    static const std::vector<std::string> m = {"PLATE", "ZONE", "CROWD_DETECTION", "FIRE", "FOOTFALL", "FALL_DETECTION"};
    return m;
}

std::string module_category(const std::string& module) {
    if (module == "PLATE") return "vehicle";
    if (module == "ZONE") return "zone";
    if (module == "FIRE") return "fire";
    if (module == "FOOTFALL") return "footfall";
    return "anomaly";  // CROWD_DETECTION, FALL_DETECTION
}

// ------------------------------------------------------------------ parsers
static std::string str_of(const json& o, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        json v = get_or_null(o, k);
        if (v.is_string() && !v.get_ref<const std::string&>().empty()) return v.get<std::string>();
        if (v.is_number()) return py_str(v);
    }
    return "";
}

static std::vector<std::string> module_list(const json& v) {
    std::vector<std::string> out;
    if (v.is_array()) {
        for (const json& x : v)
            if (x.is_string()) out.push_back(x.get<std::string>());
    } else if (v.is_string()) {
        const std::string s = strip(v.get<std::string>());
        json parsed = starts_with(s, "[") ? json::parse(s, nullptr, false) : json();
        if (parsed.is_array()) return module_list(parsed);
        for (const auto& x : split_list(s)) out.push_back(x);
    }
    return out;
}

std::string main_stream(const std::string& url) {
    const auto q = url.find_first_of("?#");
    std::string path = url.substr(0, q), rest = q == std::string::npos ? "" : url.substr(q);
    if (ends_with(path, "_detect")) path.resize(path.size() - 7);
    return path + rest;
}

std::string rewrite_rtsp_host(const std::string& url, const std::string& host) {
    if (host.empty() || url.empty()) return url;
    // rtsp://[user:pass@]hostname[:port]/path
    const auto scheme = url.find("://");
    if (scheme == std::string::npos) return url;
    const size_t auth_start = scheme + 3;
    const auto path_pos = url.find('/', auth_start);
    const std::string authority = url.substr(auth_start, path_pos == std::string::npos ? std::string::npos : path_pos - auth_start);
    const auto at = authority.rfind('@');
    const std::string userinfo = at == std::string::npos ? "" : authority.substr(0, at + 1);
    const std::string hostport = at == std::string::npos ? authority : authority.substr(at + 1);
    std::string old_host = hostport;
    const auto colon = hostport.find(':');
    std::string port;
    if (colon != std::string::npos) {
        old_host = hostport.substr(0, colon);
        port = hostport.substr(colon);  // includes ':'
    }
    std::string lower = old_host;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower != "127.0.0.1" && lower != "localhost" && lower != "host.docker.internal") return url;
    if (lower == host) return url;
    const std::string path = path_pos == std::string::npos ? "" : url.substr(path_pos);
    return url.substr(0, auth_start) + userinfo + host + port + path;
}

std::vector<VmsCamera> parse_camera_list(const json& payload, const std::vector<std::string>& zone_ids,
                                         const std::string& rtsp_host) {
    const json list = payload.is_array() ? payload : get_or_null(payload, "cameras");
    std::vector<VmsCamera> out;
    if (!list.is_array()) return out;
    for (const json& c : list) {
        if (!c.is_object()) continue;
        VmsCamera cam;
        cam.code = str_of(c, {"code"});
        cam.id = str_of(c, {"id", "camera_id"});
        if (cam.code.empty() || cam.id.empty()) continue;
        if (!zone_ids.empty() &&
            std::find(zone_ids.begin(), zone_ids.end(), str_of(c, {"zone_id"})) == zone_ids.end())
            continue;
        cam.name = str_of(c, {"name"});
        if (cam.name.empty()) cam.name = cam.code;
        for (const auto& code : module_list(get_or_null(c, "ai_modules"))) {
            const std::string m = canonical_module(code);
            if (m.empty() || cam.module_codes.count(m)) continue;
            cam.modules.push_back(m);
            cam.module_codes[m] = upper_trim(code);
        }
        if (cam.modules.empty()) continue;
        const json rs = get_or_null(c, "restream_urls");
        std::string url;
        if (rs.is_object()) {
            url = str_of(rs, {cam.module_codes[cam.modules[0]].c_str()});
            for (auto it = rs.begin(); url.empty() && it != rs.end(); ++it)
                if (it->is_string()) url = it->get<std::string>();
        }
        if (url.empty()) url = str_of(c, {"restream_url", "rtsp_url", "url", "stream_url"});
        if (url.empty()) continue;
        cam.url = rewrite_rtsp_host(main_stream(url), rtsp_host);
        out.push_back(std::move(cam));
    }
    return out;
}

static json points_of(const json& z) {
    for (const char* k : {"points", "polygon", "coordinates", "coords", "vertices", "area"}) {
        json v = get_or_null(z, k);
        if (v.is_array() && !v.empty()) return v;
    }
    return json::array();
}

static bool active(const json& o) {
    json a = get_or_null(o, "is_active");
    return a.is_null() || py_truthy(a);
}

static bool line_shape(const json& z) {
    return py_str(get_or_null(z, "shape_type")) == "line_crossing" || get_or_null(z, "line").is_object();
}

static json zone_array(const json& payload) {
    if (payload.is_array()) return payload;
    for (const char* k : {"ai_zones", "zones", "polygons", "regions"}) {
        json v = get_or_null(payload, k);
        if (v.is_array()) return v;
    }
    for (const char* k : {"data", "payload", "result"}) {
        json v = get_or_null(payload, k);
        if (v.is_object() || v.is_array()) return zone_array(v);
    }
    return json::array();
}

std::vector<VmsZone> parse_zones(const json& payload) {
    std::vector<VmsZone> out;
    for (const json& z : zone_array(payload)) {
        if (!z.is_object() || !active(z) || line_shape(z)) continue;
        json pts = points_of(z);
        if (pts.size() < 3) continue;
        out.push_back({str_of(z, {"id"}), str_of(z, {"code"}), str_of(z, {"name", "zone_name"}), pts});
    }
    return out;
}

static VmsLine line_of(const json& l) {
    VmsLine v{str_of(l, {"id"}), str_of(l, {"code"}), str_of(l, {"name"}), json(), json()};
    json ln = get_or_null(l, "line");
    json pts = ln.is_object() ? points_of(ln) : points_of(l);
    if (pts.size() >= 2) v.line = {{"points", json::array({pts.front(), pts.back()})}};
    for (const char* k : {"direction_point", "point", "arrow"}) {
        json a = get_or_null(l, k);
        if (a.is_object() || (a.is_array() && a.size() == 2)) {
            v.arrow = a;
            break;
        }
    }
    return v;
}

std::vector<VmsLine> parse_lines(const json& payload) {
    std::vector<VmsLine> out;
    json arr = payload.is_array() ? payload : get_or_null(payload, "lines");
    if (!arr.is_array()) return out;
    for (const json& l : arr) {
        if (!l.is_object() || !active(l)) continue;
        VmsLine v = line_of(l);
        if (!v.line.is_null()) out.push_back(std::move(v));
    }
    return out;
}

// ------------------------------------------------------------------ directory
std::vector<std::string> Directory::subscriptions() const {
    std::vector<std::string> t;
    if (!s_.organization_id.empty()) t.push_back("smart_vms/cameras/company/" + s_.organization_id);
    for (const auto& z : s_.zone_ids) t.push_back("smart_vms/cameras/zone/" + z);
    t.push_back("smart_vms/cameras/+/ai_zones/+");
    t.push_back("smart_vms/cameras/+/ai_zones/+/lines");
    t.push_back("smart_vms/ai_config/state/+/PLATE/violations");
    return t;
}

static std::vector<std::string> split_topic(const std::string& t) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : t) {
        if (c == '/') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

bool Directory::on_message(const std::string& topic, const std::string& payload) {
    json j = json::parse(payload, nullptr, false);
    if (j.is_discarded()) return false;
    const auto p = split_topic(topic);
    std::lock_guard<std::mutex> lk(mu_);
    auto known = [&](const std::string& code, const std::string& uuid) {
        for (const auto& [t, list] : lists_)
            for (const auto& c : parse_camera_list(list, s_.zone_ids, s_.rtsp_host))
                if (c.code == code || (!uuid.empty() && c.id == uuid)) return true;
        return false;
    };
    if (p.size() == 4 && p[0] == "smart_vms" && p[1] == "cameras" && (p[2] == "company" || p[2] == "zone")) {
        lists_[topic] = j;
        return true;
    }
    if (p.size() >= 5 && p[0] == "smart_vms" && p[1] == "cameras" && p[3] == "ai_zones") {
        const std::string module = upper_trim(p[4]);
        if (canonical_module(module).empty()) return false;
        if (p.size() == 5)
            zones_[{p[2], module}] = j;
        else if (p.size() == 6 && p[5] == "lines")
            lines_[{p[2], module}] = j;
        else
            return false;
        const std::string uuid = str_of(j, {"camera_id"});
        if (!uuid.empty()) topic_uuid_[p[2]] = uuid;
        return known(p[2], uuid.empty() ? topic_uuid_[p[2]] : uuid);
    }
    if (p.size() == 6 && p[1] == "ai_config" && p[2] == "state" && p[5] == "violations") {
        violations_[p[3]] = j;
        return true;
    }
    return false;
}

bool Directory::has_cameras() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !lists_.empty();
}

static std::string newest_update(const json& payload) {
    std::string best = str_of(payload, {"updated_at", "timestamp"});
    json items = get_or_null(payload, "lines");
    if (!items.is_array()) items = zone_array(payload);
    for (const json& x : items)
        if (x.is_object()) best = std::max(best, str_of(x, {"updated_at", "created_at"}));
    return best;
}

const json* Directory::pick(const Store& store, const VmsCamera& cam, const std::string& module) const {
    const json* best = nullptr;
    std::tuple<int, std::string, int> best_rank{-1, "", -1};
    for (const auto& [key, payload] : store) {
        const auto& [code, mcode] = key;
        if (canonical_module(mcode) != module) continue;
        std::string uuid = str_of(payload, {"camera_id"});
        if (uuid.empty())
            if (auto it = topic_uuid_.find(code); it != topic_uuid_.end()) uuid = it->second;
        const bool by_id = !uuid.empty() && uuid == cam.id;
        if (!by_id && (code != cam.code || !uuid.empty())) continue;  // another camera's (a reused code)
        std::tuple<int, std::string, int> rank{mcode == cam.module_codes.at(module), newest_update(payload),
                                               code == cam.code};
        if (rank > best_rank) best_rank = rank, best = &payload;
    }
    return best;
}

std::vector<VmsZone> Directory::zones_of(const VmsCamera& cam, const std::string& module) const {
    const json* z = pick(zones_, cam, module);
    return z ? parse_zones(*z) : std::vector<VmsZone>{};
}

std::vector<VmsLine> Directory::lines_of(const VmsCamera& cam, const std::string& module) const {
    std::vector<VmsLine> out;
    if (const json* l = pick(lines_, cam, module)) out = parse_lines(*l);
    if (out.empty())  // the lines inside the zones payload (shape_type line_crossing)
        if (const json* z = pick(zones_, cam, module))
            for (const json& x : zone_array(*z))
                if (x.is_object() && active(x) && line_shape(x)) {
                    VmsLine v = line_of(x);
                    if (!v.line.is_null()) out.push_back(std::move(v));
                }
    return out;
}

std::optional<json> Directory::violations_of(const VmsCamera& cam) const {
    auto it = violations_.find(cam.id);
    if (it == violations_.end()) return std::nullopt;
    return it->second;
}

static std::string label_of(const VmsLine& l) {
    for (const std::string& s : {l.name, l.code}) {
        const std::string u = upper_trim(s);
        if (u == "IN" || u == "OUT" || u == "REVERSE_DIRECTION") return u;
    }
    return upper_trim(l.name.empty() ? l.code : l.name);
}

// a_to_b (LineCrosser) = moving to the side of the normal (-dy, dx); the VMS arrow marks the IN side
static std::string in_direction(const VmsLine& l) {
    const json pts = l.line["points"];
    auto xy = [](const json& p) -> std::pair<double, double> {
        if (p.is_array()) return {p[0].get<double>(), p[1].get<double>()};
        return {p.value("x", 0.0), p.value("y", 0.0)};
    };
    auto [ax, ay] = xy(pts[0]);
    auto [bx, by] = xy(pts[1]);
    if (l.arrow.is_null()) return "a_to_b";
    auto [px, py] = xy(l.arrow);
    const double s = (px - (ax + bx) / 2) * -(by - ay) + (py - (ay + by) / 2) * (bx - ax);
    return s >= 0 ? "a_to_b" : "b_to_a";
}

static std::string short_hash(const std::string& s) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016zx", std::hash<std::string>{}(s));
    return buf;
}

json Directory::runtime_config(const json& base, std::map<std::string, long long>& ids) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::map<std::string, VmsCamera> merged;  // by code; a later list adds modules
    for (const auto& [t, list] : lists_)
        for (auto& c : parse_camera_list(list, s_.zone_ids, s_.rtsp_host)) {
            auto [it, fresh] = merged.emplace(c.code, c);
            if (!fresh)
                for (const auto& m : c.modules)
                    if (!it->second.module_codes.count(m)) {
                        it->second.modules.push_back(m);
                        it->second.module_codes[m] = c.module_codes[m];
                    }
        }
    long long next = 1;
    for (const auto& [k, v] : ids) next = std::max(next, v + 1);
    auto id_of = [&](const std::string& key) {
        auto [it, fresh] = ids.emplace(key, next);
        if (fresh) ++next;
        return it->second;
    };
    json cams = json::array(), rules = json::array();
    std::set<std::string> no_zone;
    std::map<std::string, RuleRef> refs;
    std::map<std::string, VmsCamera> by_box;
    for (const auto& [code, cam] : merged) {
        const long long cid = id_of("camera:" + code);
        const std::string scid = std::to_string(cid);
        by_box[scid] = cam;
        cams.push_back({{"id", cid}, {"code", code}, {"name", cam.name}, {"rtsp_url", cam.url}, {"source_url", cam.url},
                        {"is_active", true}, {"fps", nullptr}, {"vms_id", cam.id}});
        int slot = 0;
        auto add = [&](const std::string& module, const std::string& type, json cfg, bool enabled, const VmsZone* z,
                       const VmsLine* l) {
            const long long rid = cid * 100 + (++slot);
            RuleRef ref{module, cam.id, code, "", "", ""};
            if (z) {
                ref.zone_id = z->id, ref.zone_code = z->code, ref.zone_name = z->name;
                if (!z->name.empty()) cfg["name"] = z->name;
            }
            if (l) ref.zone_id = l->id, ref.zone_code = l->code, ref.zone_name = l->name.empty() ? l->code : l->name;
            ref.in_direction = cfg.value("in_direction", "");
            refs[std::to_string(rid)] = ref;
            rules.push_back({{"id", rid}, {"camera_id", cid}, {"type", type}, {"config", cfg}, {"is_enabled", enabled}});
            return rid;
        };
        for (const auto& module : cam.modules) {
            const auto zones = zones_of(cam, module);
            const auto lines = lines_of(cam, module);
            if (module == "PLATE") {
                const VmsZone* zone = nullptr;
                for (const auto& z : zones)
                    if (upper_trim(z.name) == "PLATE" || upper_trim(z.code) == "PLATE") zone = &z;
                if (!zone && !zones.empty()) zone = &zones[0];
                if (!zone) {  // as the VMS app: no PLATE polygon = no plate reading, no violations, no events
                    no_zone.insert(code + " " + module);
                    continue;
                }
                by_box[scid].plate_polygon = zone->points;
                json cfg = {{"logic", "aioc"}, {"send_mode", s_.send_mode}, {"polygon", zone->points}};
                add(module, "plate_recognition", cfg, true, zone, nullptr);
                const auto state = violations_of(cam);
                auto allowed = [&](const char* vcode) {
                    if (!state) return !s_.require_mqtt_config;
                    json en = get_or_null(*state, "module_enabled");
                    if (!en.is_null() && !py_truthy(en)) return false;
                    for (const json& c : get_or_null(*state, "allowed_codes"))
                        if (c.is_string() && upper_trim(c.get<std::string>()) == vcode) return true;
                    return false;
                };
                add(module, "no_helmet", json::object(), allowed("NO_HELMET"), nullptr, nullptr);
                add(module, "overload_passenger", json::object(), allowed("OVERLOAD_PASSENGER"), nullptr, nullptr);
                for (const auto& l : lines) {
                    if (l.arrow.is_null()) continue;  // a direction needs the arrow
                    const std::string label = label_of(l);
                    json cfg2 = {{"line", l.line}, {"point", l.arrow}};
                    if (label == "IN" || label == "OUT") {
                        cfg2["label"] = label;
                        add(module, "direction_line", cfg2, true, nullptr, &l);
                    } else if (label == "REVERSE_DIRECTION") {
                        add(module, "wrong_way", cfg2, allowed("WRONG_WAY"), nullptr, &l);
                    }
                }
            } else if (module == "ZONE" || module == "CROWD_DETECTION") {
                if (zones.empty()) no_zone.insert(code + " " + module);
                for (const auto& z : zones)
                    add(module, module == "ZONE" ? "intrusion" : "crowd_count", {{"polygon", z.points}}, true, &z, nullptr);
            } else if (module == "FIRE" || module == "FALL_DETECTION") {
                const std::string type = module == "FIRE" ? "fire_smoke" : "person_down";
                if (zones.empty()) add(module, type, json::object(), true, nullptr, nullptr);
                for (const auto& z : zones) add(module, type, {{"polygon", z.points}}, true, &z, nullptr);
            } else if (module == "FOOTFALL") {
                for (const auto& l : lines)
                    add(module, "line_cross",
                        {{"line", l.line}, {"create_events", true}, {"in_direction", in_direction(l)}}, true, nullptr, &l);
            }
        }
    }
    for (const auto& k : no_zone)  // logged when it changes, not on every rebuild
        if (!no_zone_.count(k)) LOGI(LOGN, "camera %s: no zone drawn yet", k.c_str());
    for (const auto& k : no_zone_)
        if (!no_zone.count(k)) LOGI(LOGN, "camera %s: zone received", k.c_str());
    no_zone_ = std::move(no_zone);
    refs_ = std::move(refs);
    by_box_id_ = std::move(by_box);
    json out = {{"cameras", cams},
                {"rules", rules},
                {"models", get_or_null(base, "models").is_array() ? base["models"] : json::array()},
                {"employees", json::array()},
                {"plates", json::array()},
                {"settings", get_or_null(base, "settings").is_object() ? base["settings"] : json::object()}};
    out["version"] = "vms-" + short_hash(dumps(out));
    return out;
}

std::optional<RuleRef> Directory::rule_ref(const std::string& rule_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = refs_.find(rule_id);
    if (it == refs_.end()) return std::nullopt;
    return it->second;
}

std::optional<VmsCamera> Directory::camera(const std::string& box_camera_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_box_id_.find(box_camera_id);
    if (it == by_box_id_.end()) return std::nullopt;
    return it->second;
}

std::vector<VmsCamera> Directory::cameras() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<VmsCamera> out;
    for (const auto& [k, v] : by_box_id_) out.push_back(v);
    return out;
}

}  // namespace aibox::vms
