// Central mode control plane: the box runs AI only. Config = the Smart VMS retained topics (vms_config.hpp, plus the
// box's models / settings from the base bundle); events = images PUT to the VMS S3 then smart_vms/ai_events/{MODULE}
// (QoS 1); LiveView = smart_vms/ai/bbox/{camera_code} (QoS 0). Status stays local (health.json).
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>

#include "control_plane.hpp"
#include "mqtt.hpp"
#include "vms/pacer.hpp"
#include "vms/s3.hpp"
#include "vms/vms_config.hpp"
#include "vms/vms_encode.hpp"

namespace aibox::vms {

// what VmsPlane publishes through (MosquittoBus; a fake in tests)
class Publisher {
public:
    virtual ~Publisher() = default;
    virtual bool publish(const std::string& topic, const std::string& body, int qos) = 0;
    virtual bool connected() = 0;
};

// what VmsPlane uploads through (S3Client; a fake in tests)
class Uploader {
public:
    virtual ~Uploader() = default;
    virtual PutResult put(const std::string& key, const std::string& jpeg) = 0;
};

class VmsPlane final : public ControlPlane {
public:
    // bus / s3: injected (tests) or created from the settings (nullptr)
    explicit VmsPlane(VmsSettings s, Publisher* bus = nullptr, Uploader* s3 = nullptr);
    ~VmsPlane() override;

    void set_on_change(std::function<void()> fn) { on_change_ = std::move(fn); }  // before start()
    std::string name() const override { return "vms"; }
    void start() override;
    void close() override;
    json metrics() override;
    json get_config() override;
    void post_status(const json&) override {}
    void publish_event(const OutgoingEvent& ev) override;
    void publish_live(const std::string& camera_id, const json& payload) override;
    // a retained message (the bus callback; tests)
    void on_message(const std::string& topic, const std::string& payload);

    static constexpr int IMAGE_RETRIES = 3;
    // the retained zones / lines follow the camera list within ~0.5 s: the first config waits for them (a config
    // without the zones would stop every camera for a moment)
    static constexpr double SETTLE_S = 1.5;  // pipeline passes (~10 s apart) before an event goes without its image

private:
    bool upload(const std::string& name, const RuleRef& ref, const OutgoingEvent& ev, ImageKeys& keys);

    VmsSettings s_;
    Directory dir_;
    std::unique_ptr<MosquittoBus> own_bus_;
    std::unique_ptr<Publisher> own_pub_;
    std::unique_ptr<Uploader> own_s3_;
    Publisher* bus_;
    Uploader* s3_;
    std::function<void()> on_change_;
    std::unique_ptr<BboxPacer> pacer_;  // started with the bus (start()); off: bboxes sent on arrival
    std::atomic<bool> pacing_{false};
    double first_msg_ = -1;  // mono_s() of the first retained message

    std::mutex mu_;
    json base_;
    std::map<std::string, long long> ids_;
    std::map<std::string, ImageKeys> planned_;   // event name -> object keys (a retried PUT reuses the key)
    std::map<std::string, int> image_failed_;    // event name -> passes with a failed upload
    struct LiveState {
        double last = -1e9;
        bool had = false;
        double last_pts = -1;  // frame time and body of the last bbox message (half-way frames)
        json last_body;
    };
    std::map<std::string, LiveState> live_;
    std::map<std::string, BboxSmoother> smooth_;  // per box camera
    std::atomic<long long> sent_{0}, skipped_{0}, image_errors_{0}, bbox_sent_{0}, config_msgs_{0};
};

}  // namespace aibox::vms
