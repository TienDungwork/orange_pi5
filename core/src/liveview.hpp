// LiveView metadata payloads (port of LiveView in runner/aibox_runner/mqtt.py) and the MQTT bus interface.
// C1 ships the payload builder and a null bus; the libmosquitto bus is phase C2.
#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "rules/camera_rules.hpp"

namespace aibox {

extern const std::map<std::string, std::string> CLASS_COLORS;
extern const std::map<std::string, int> CLASS_IDS;
json camera_key(const std::string& cid);  // "3" -> 3, other ids stay strings

class LiveView {
public:
    explicit LiveView(double min_conf_ = 0.3, double interval_s_ = 0.0) : min_conf(min_conf_), interval_s(interval_s_) {}
    // the "counters" of the counting functions (Nx counter objects; the web ignores them) go out when they changed and
    // at least this often while unchanged, so the Nx plugin can keep its live-only counter objects on screen
    static constexpr double counters_period_s = 1.0;

    // nullopt = nothing to publish now (rate limit); now = monotonic seconds. shown: the boxes displayed in this frame
    // (also when rate limited; pointers into msg). Each box carries "rules" (CameraRules::concerns, omitted when empty):
    // [{"rule_id", "type", "zone"? | "line"?, "dwell_s"?, "dir"?}] - the Nx plugin's Function / Zone / Line attributes
    // and, on vehicle boxes, "attrs" (CameraRules::box_attrs): {"brand", "color", "seat"} once known, {"pending": true}
    // while a young car may still get them - the Nx plugin's Vehicle Color / Brand / Type
    std::optional<json> build(const Boxes& msg, const CameraRules* rules, std::optional<double> now = std::nullopt,
                              std::vector<const Obj*>* shown_out = nullptr);
    double min_conf, interval_s;

private:
    std::map<std::string, std::map<TrackKey, double>> confirmed_;
    std::map<std::string, double> last_;
    std::map<std::string, bool> was_empty_;
    std::map<std::string, std::pair<double, json>> counters_last_;  // camera -> (time, counters) last published
};

// The payload as the Python runner publishes it: json.dumps(payload, ensure_ascii=False, separators=(",", ":")) of a
// dict built in a fixed key order (camera_id, timestamp, event_type, bounding_boxes, ...). nlohmann sorts object keys,
// so the LiveView payload is re-serialised in the runner's insertion order: byte-identical messages.
std::string liveview_dumps(const json& payload);

class IMqttBus {
public:
    virtual ~IMqttBus() = default;
    virtual void start() {}
    virtual void close() {}
    virtual std::string metadata_topic(const std::string& camera_id) = 0;
    virtual void publish(const std::string& topic, const std::string& body, int qos = 0) = 0;
    void publish_json(const std::string& topic, const json& payload, int qos = 0) { publish(topic, dumps(payload), qos); }
    virtual bool connected() = 0;
    virtual long long published() = 0;
    virtual long long dropped() = 0;
};

// no broker (built without libmosquitto, --no-mqtt, tests)
class NullMqttBus : public IMqttBus {
public:
    explicit NullMqttBus(std::string prefix = "aibox") : prefix_(std::move(prefix)) {}
    std::string metadata_topic(const std::string& cid) override { return prefix_ + "/camera/" + cid + "/metadata"; }
    void publish(const std::string&, const std::string&, int) override {}
    bool connected() override { return false; }
    long long published() override { return 0; }
    long long dropped() override { return 0; }

private:
    std::string prefix_;
};

}  // namespace aibox
