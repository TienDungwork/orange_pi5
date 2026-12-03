// Smart VMS (aioc.atin.vn) configuration side: the settings of the central mode, the module table (VMS ai_modules ->
// box functions) and the retained-topic directory that turns the VMS camera list / ai_zones / lines / violation
// state into the box runtime config (the schema of aiboxd GET /runtime/config). Pure: no I/O, no threads (tests).
#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "util.hpp"

namespace aibox::vms {

struct VmsSettings {
    std::string mqtt_host = "192.168.1.250";
    int mqtt_port = 18648;
    std::optional<std::string> mqtt_user, mqtt_pass;
    std::string client_id;  // "" = aibox_edge_<hostname>
    std::string organization_id;
    std::vector<std::string> zone_ids;  // IAM zones to take cameras from (empty = the whole organization)
    std::string s3_endpoint = "http://192.168.1.250:18646", s3_bucket = "vms-captures", s3_region = "us-east-1";
    std::string s3_access_key, s3_secret_key;
    int send_mode = 1;                 // PLATE: 1 = valid plates only, 2 = all
    bool require_mqtt_config = false;  // violations without a .../violations state: false = allowed
    double bbox_fps = 30;              // smart_vms/ai/bbox messages per camera per second, a cap (30: every frame)
    double bbox_max_delay_s = 0.3;     // even playout by frame time (VMS app jitter buffer); 0 = send on arrival
    bool dry_run = false;              // log the payloads, no S3 PUT, no MQTT publish
    std::string base_config;           // models + settings of the box (exported from aiboxd)
    std::string state_dir;             // stable camera / rule ids (vms_ids.json)
    // VMS often publishes rtsp://127.0.0.1:18555/... (placeholder on the broker host).
    // Same idea as sample_mqtt DS_RTSP_HOST: rewrite localhost / 127.0.0.1 to this host.
    std::string rtsp_host;

    static VmsSettings from_env(const std::map<std::string, std::string>& env);
};

// VMS module code (and its aliases) -> the canonical module the box serves, "" = not served
std::string canonical_module(const std::string& code);
const std::vector<std::string>& served_modules();
// S3 folder of a module's snapshots
std::string module_category(const std::string& module);

struct VmsZone {
    std::string id, code, name;
    json points;  // [{x, y}] normalized
};

struct VmsLine {
    std::string id, code, name;
    json line;   // {points: [{x, y}, {x, y}]}
    json arrow;  // {x, y} or null
};

struct VmsCamera {
    std::string id, code, name, url;
    std::vector<std::string> modules;  // canonical, served, in VMS order
    std::map<std::string, std::string> module_codes;  // canonical -> the code the VMS used (zone topics)
    json plate_polygon;  // the PLATE zone (bbox: only the vehicles anchored inside, as the VMS app)
};

// what a box rule stands for on the VMS side (event encoding)
struct RuleRef {
    std::string module;  // canonical
    std::string camera_vms_id, camera_code;
    std::string zone_id, zone_code, zone_name;
    std::string in_direction;  // FOOTFALL: the LineCrosser direction that is "IN" (a_to_b / b_to_a)
};

class Directory {
public:
    explicit Directory(VmsSettings s) : s_(std::move(s)) {}
    // the topics to subscribe (retained)
    std::vector<std::string> subscriptions() const;
    // a retained message; true when it can change the runtime config
    bool on_message(const std::string& topic, const std::string& payload);
    bool has_cameras() const;
    // runtime config from the current state; base = {models, settings} of the box; ids = stable box ids by VMS key
    // (updated with new keys)
    json runtime_config(const json& base, std::map<std::string, long long>& ids) const;
    std::optional<RuleRef> rule_ref(const std::string& rule_id) const;
    std::optional<VmsCamera> camera(const std::string& box_camera_id) const;
    std::vector<VmsCamera> cameras() const;

private:
    using Store = std::map<std::pair<std::string, std::string>, json>;  // (topic camera code, module code) -> payload
    // the payload of a camera's module: matched by the camera_id inside (the VMS may publish a renamed camera's
    // zones under its old code) or by the topic code; the exact module code first, then the newest updated_at
    const json* pick(const Store& store, const VmsCamera& cam, const std::string& module) const;
    std::vector<VmsZone> zones_of(const VmsCamera& cam, const std::string& module) const;
    std::vector<VmsLine> lines_of(const VmsCamera& cam, const std::string& module) const;
    std::optional<json> violations_of(const VmsCamera& cam) const;

    VmsSettings s_;
    mutable std::mutex mu_;
    std::map<std::string, json> lists_;  // camera list topic -> cameras array
    Store zones_;                                  // ai_zones payloads
    Store lines_;                                  // lines payloads
    std::map<std::string, std::string> topic_uuid_;  // topic camera code -> camera_id seen in its payloads
    std::map<std::string, json> violations_;                     // camera uuid -> state payload
    mutable std::map<std::string, RuleRef> refs_;                // box rule id -> VMS side (last build)
    mutable std::map<std::string, VmsCamera> by_box_id_;         // box camera id -> VMS camera (last build)
    mutable std::set<std::string> no_zone_;                       // "<camera> <module>" logged without a zone
};

// parsers (tests)
std::vector<VmsCamera> parse_camera_list(const json& payload, const std::vector<std::string>& zone_ids,
                                         const std::string& rtsp_host = "");
std::vector<VmsZone> parse_zones(const json& payload);
std::vector<VmsLine> parse_lines(const json& payload);
std::string main_stream(const std::string& url);  // ..._detect -> ... (VMS hands out the sub stream)
std::string rewrite_rtsp_host(const std::string& url, const std::string& host);

}  // namespace aibox::vms
