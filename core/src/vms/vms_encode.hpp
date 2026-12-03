// Box event / LiveView frame -> Smart VMS payloads (http://192.168.1.250:18656/api/mqtt-ai-events): one encoder
// per module; every key the docs list is present (null when unknown). Pure functions (golden tests).
#pragma once

#include <map>
#include <optional>
#include <string>

#include "vms/vms_config.hpp"

namespace aibox::vms {

struct ImageKeys {
    std::string snapshot;             // object_key of the full frame, "" = none / upload failed
    std::optional<std::string> crop;  // object_key of the crop (PLATE: plate crop)
};

struct VmsMessage {
    std::string topic;
    json body;
};

// "2025-10-09T08:53:20.123Z" -> "2025-10-09T08:53:20.123000+00:00"
std::string event_time(const std::string& occurred_at);

// the S3 categories of an event's images: (snapshot, crop)
std::pair<std::string, std::string> image_categories(const RuleRef& ref);

// payload = the box event (build_payload: details.rule_type / class / confidence / extra, occurred_at);
// nullopt = nothing to send for this rule
std::optional<VmsMessage> encode_event(const json& payload, const RuleRef& ref, const std::string& organization_id,
                                       const ImageKeys& keys);

// LiveView box metadata (liveview.cpp) -> smart_vms/ai/bbox/{camera_code}; a camera with a PLATE polygon sends
// only the vehicles whose anchor (centre x, 12 % of the height above the bottom) is inside it
VmsMessage encode_bbox(const json& liveview, const VmsCamera& cam, const std::string& organization_id);

// the bbox message half-way between two (same ids: averaged box; the frame sampling leaves a 80 ms hole every
// 4th frame at 20 of 25 fps, the half-way frame makes the playout ~40 ms even like the 25 fps VMS app)
json midpoint_bbox(const json& prev_body, const json& body);

// display smoothing of one camera's boxes (the VMS app's bbox_smoother): alpha-beta filter on the centre
// (alpha 0.5, beta 1/6), EMA on the size (0.4); a track missing from a frame coasts on its velocity for up to 3 frames;
// a new track or a gap over 1 s starts from the measurement
class BboxSmoother {
public:
    // boxes = LiveView bounding_boxes (normalized x, y, w, h, track_id); t = frame time (s)
    json apply(const json& boxes, double t);

private:
    struct Track {
        double cx = 0, cy = 0, w = 0, h = 0, vx = 0, vy = 0, t = 0;
        int missed = 0;
        json box;
    };
    std::map<long long, Track> tracks_;
};

}  // namespace aibox::vms
