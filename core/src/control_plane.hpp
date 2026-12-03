// Control plane: where the core's runtime config comes from and where its outputs go (events, LiveView boxes,
// status). AiboxdPlane = the box web (aiboxd HTTP API + local MQTT). The AI pipeline (rules, plate / violation
// logic, tracks, event images) does not depend on which plane is used.
#pragma once

#include <string>

#include "api.hpp"
#include "events.hpp"
#include "liveview.hpp"

namespace aibox {

class ControlPlane {
public:
    virtual ~ControlPlane() = default;
    virtual std::string name() const = 0;
    virtual void start() {}
    virtual void close() {}
    virtual json metrics() { return json::object(); }
    // aiboxd-only features: face enrollment, attendance / counter reports, Nx track shots
    virtual bool box_features() const { return false; }
    // runtime config, aiboxd GET /runtime/config schema; throws ApiError when unavailable
    virtual json get_config() = 0;
    virtual void post_status(const json& status) = 0;
    // one spooled event; throws ApiError: retryable() = retried later, otherwise the event is rejected
    virtual void publish_event(const OutgoingEvent& ev) = 0;
    // LiveView boxes of one frame (best effort)
    virtual void publish_live(const std::string& camera_id, const json& payload) = 0;
};

// aiboxd POST /events body: the event JSON + base64 image + crop media (+ Nx best shot, ephemeral)
json aiboxd_event_body(const OutgoingEvent& ev);

class AiboxdPlane final : public ControlPlane {
public:
    AiboxdPlane(IApi& api, IMqttBus& mqtt) : api_(api), mqtt_(mqtt) {}
    std::string name() const override { return "aiboxd"; }
    bool box_features() const override { return true; }
    json get_config() override { return api_.get_config(); }
    void post_status(const json& status) override { api_.post_status(status); }
    void publish_event(const OutgoingEvent& ev) override { api_.post_event(aiboxd_event_body(ev)); }
    void publish_live(const std::string& camera_id, const json& payload) override {
        mqtt_.publish(mqtt_.metadata_topic(camera_id), liveview_dumps(payload));
    }

private:
    IApi& api_;
    IMqttBus& mqtt_;
};

}  // namespace aibox
