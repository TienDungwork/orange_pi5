// MQTT bus over libmosquitto (port of MqttBus in runner/aibox_runner/mqtt.py; from the C2 branch, commit eb9766c):
// LiveView metadata publisher (<prefix>/camera/<id>/metadata, QoS 0) and the <prefix>/config/changed listener (QoS 1).
// Other subscriptions (add_subscription + set_message_handler, before start()) receive topic + payload: the central
// Smart VMS bus (vms/vms_plane.hpp) uses an empty prefix and only these.
//
// Threading / locking:
//  - libmosquitto runs its network loop on its own thread (mosquitto_loop_start). The connect / disconnect / message
//    callbacks run there; they only touch atomics / subs_mu_ and call on_config_changed (must be thread-safe: the core
//    passes Signal::set).
//  - publish() is called from the engine reader thread. mu_ guards the lifetime of the client handle: publish holds it
//    while using the handle; close() takes the handle out under mu_, then disconnects, joins the loop thread
//    (mosquitto_loop_stop) and destroys the client outside the lock. Callbacks never take mu_, so joining the loop
//    thread cannot deadlock.
//  - close() is idempotent and run by the destructor: no callback runs after close() returns.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "liveview.hpp"

struct mosquitto;

namespace aibox {

bool mqtt_available();  // built with libmosquitto

class MosquittoBus final : public IMqttBus {
public:
    MosquittoBus(std::string host, int port, std::optional<std::string> username, std::optional<std::string> password,
                 std::string prefix = "aibox", std::function<void()> on_config_changed = nullptr, bool enabled = true,
                 std::string client_id = "");
    ~MosquittoBus() override;
    MosquittoBus(const MosquittoBus&) = delete;
    MosquittoBus& operator=(const MosquittoBus&) = delete;

    using MessageFn = std::function<void(const std::string& topic, const std::string& payload)>;
    void add_subscription(std::string filter, int qos);  // before start(); (re)subscribed on every connect
    void set_message_handler(MessageFn fn);              // before start(); runs on the loop thread
    void start() override;
    void close() override;
    std::string metadata_topic(const std::string& camera_id) override { return prefix_ + "/camera/" + camera_id + "/metadata"; }
    void publish(const std::string& topic, const std::string& body, int qos = 0) override;
    bool try_publish(const std::string& topic, const std::string& body, int qos);  // false: not queued (offline)
    bool connected() override { return connected_.load(); }
    long long published() override { return published_.load(); }
    long long dropped() override { return dropped_.load(); }
    long long config_notifications() const { return notified_.load(); }
    std::vector<std::string> subscriptions() {  // topics subscribed on (re)connect
        std::lock_guard<std::mutex> lk(subs_mu_);
        return subs_;
    }

    // libmosquitto callbacks (C linkage trampolines call these on the loop thread)
    void handle_connect(int rc, mosquitto* m);  // m: the handle the callback belongs to
    void handle_disconnect(int rc);
    void handle_message(const std::string& topic, const std::string& payload = "");

private:
    struct Deleter {
        void operator()(mosquitto* m) const;
    };
    std::string host_;
    int port_;
    std::optional<std::string> username_, password_;
    std::string prefix_;
    std::function<void()> on_config_changed_;
    bool enabled_;
    std::string client_id_;
    std::vector<std::pair<std::string, int>> extra_subs_;
    MessageFn on_message_;

    std::mutex mu_;
    std::unique_ptr<mosquitto, Deleter> client_;  // guarded by mu_
    bool loop_running_ = false;                   // guarded by mu_
    std::mutex subs_mu_;
    std::vector<std::string> subs_;
    std::atomic<bool> connected_{false};
    std::atomic<long long> published_{0}, dropped_{0}, notified_{0};
};

}  // namespace aibox
