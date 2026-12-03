#include "mqtt.hpp"

#include <unistd.h>

#ifdef AIBOX_HAVE_MOSQUITTO
#include <mosquitto.h>
#endif

namespace aibox {

static const char* LOGN = "aibox.mqtt";

#ifdef AIBOX_HAVE_MOSQUITTO
bool mqtt_available() { return true; }

static void lib_init_once() {
    static std::once_flag once;
    std::call_once(once, [] { mosquitto_lib_init(); });  // process lifetime (mosquitto_lib_cleanup never needed)
}

extern "C" {
static void on_connect_cb(mosquitto* m, void* obj, int rc) { static_cast<MosquittoBus*>(obj)->handle_connect(rc, m); }
static void on_disconnect_cb(mosquitto*, void* obj, int rc) { static_cast<MosquittoBus*>(obj)->handle_disconnect(rc); }
static void on_message_cb(mosquitto*, void* obj, const mosquitto_message* msg) {
    if (!msg || !msg->topic) return;
    std::string payload(static_cast<const char*>(msg->payload), msg->payload ? static_cast<size_t>(msg->payloadlen) : 0);
    static_cast<MosquittoBus*>(obj)->handle_message(msg->topic, payload);
}
}

void MosquittoBus::Deleter::operator()(mosquitto* m) const {
    if (m) mosquitto_destroy(m);
}
#else
bool mqtt_available() { return false; }
void MosquittoBus::Deleter::operator()(mosquitto*) const {}
#endif

MosquittoBus::MosquittoBus(std::string host, int port, std::optional<std::string> username,
                           std::optional<std::string> password, std::string prefix, std::function<void()> on_config_changed,
                           bool enabled, std::string client_id)
    : host_(std::move(host)),
      port_(port),
      username_(std::move(username)),
      password_(std::move(password)),
      prefix_(std::move(prefix)),
      on_config_changed_(std::move(on_config_changed)),
      enabled_(enabled),
      client_id_(std::move(client_id)) {
    if (client_id_.empty()) {
        char hn[256] = {0};
        if (gethostname(hn, sizeof hn - 1) != 0) hn[0] = 0;
        // not the Python runner's "aibox-runner-<host>": both may run side by side (shadow), and a broker drops the
        // older of two sessions with the same client id
        client_id_ = std::string("aibox-core-") + hn;
    }
}

MosquittoBus::~MosquittoBus() { close(); }

void MosquittoBus::add_subscription(std::string filter, int qos) { extra_subs_.emplace_back(std::move(filter), qos); }

void MosquittoBus::set_message_handler(MessageFn fn) { on_message_ = std::move(fn); }

void MosquittoBus::start() {
    if (!enabled_) return;
#ifdef AIBOX_HAVE_MOSQUITTO
    lib_init_once();
    std::lock_guard<std::mutex> lk(mu_);
    if (client_) return;
    std::unique_ptr<mosquitto, Deleter> m(mosquitto_new(client_id_.c_str(), true, this));
    if (!m) {
        LOGE(LOGN, "mosquitto_new failed");
        return;
    }
    mosquitto_int_option(m.get(), MOSQ_OPT_PROTOCOL_VERSION, MQTT_PROTOCOL_V311);
    if (username_ && !username_->empty())
        mosquitto_username_pw_set(m.get(), username_->c_str(), password_ ? password_->c_str() : "");
    mosquitto_connect_callback_set(m.get(), on_connect_cb);
    mosquitto_disconnect_callback_set(m.get(), on_disconnect_cb);
    mosquitto_message_callback_set(m.get(), on_message_cb);
    mosquitto_reconnect_delay_set(m.get(), 1, 30, true);
    // connect_async + loop_start: keeps retrying in the background while the broker is down (paho connect_async)
    int rc = mosquitto_connect_async(m.get(), host_.c_str(), port_, 30);
    if (rc != MOSQ_ERR_SUCCESS) LOGW(LOGN, "MQTT connect to %s:%d: %s (retrying)", host_.c_str(), port_, mosquitto_strerror(rc));
    rc = mosquitto_loop_start(m.get());
    if (rc != MOSQ_ERR_SUCCESS) {
        LOGE(LOGN, "MQTT loop start failed: %s", mosquitto_strerror(rc));
        return;
    }
    loop_running_ = true;
    client_ = std::move(m);
#else
    LOGW(LOGN, "built without libmosquitto: LiveView metadata and config/changed disabled");
#endif
}

void MosquittoBus::close() {
    std::unique_ptr<mosquitto, Deleter> m;
    bool loop = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m = std::move(client_);
        loop = loop_running_;
        loop_running_ = false;
    }
#ifdef AIBOX_HAVE_MOSQUITTO
    if (m) {
        mosquitto_disconnect(m.get());
        if (loop) mosquitto_loop_stop(m.get(), false);  // joins the loop thread: no callback after this
    }
#else
    (void)loop;
#endif
    connected_ = false;
    // m destroyed here (mosquitto_destroy)
}

void MosquittoBus::handle_connect(int rc, mosquitto* m) {
    if (rc != 0) {
#ifdef AIBOX_HAVE_MOSQUITTO
        LOGE(LOGN, "MQTT connect refused: %s", mosquitto_connack_string(rc));
#endif
        return;
    }
    connected_ = true;
    LOGI(LOGN, "MQTT connected to %s:%d", host_.c_str(), port_);
    std::vector<std::pair<std::string, int>> topics;
    if (!prefix_.empty()) topics.emplace_back(prefix_ + "/config/changed", 1);
    topics.insert(topics.end(), extra_subs_.begin(), extra_subs_.end());
    for (const auto& [topic, qos] : topics) {
        {
            std::lock_guard<std::mutex> lk(subs_mu_);
            subs_.push_back(topic);
            if (subs_.size() > 16) subs_.erase(subs_.begin());  // reconnect storms: bounded
        }
#ifdef AIBOX_HAVE_MOSQUITTO
        // on the loop thread, without mu_: the handle stays valid until close() has joined this thread
        if (m) mosquitto_subscribe(m, nullptr, topic.c_str(), qos);
#else
        (void)m;
        (void)qos;
#endif
    }
}

void MosquittoBus::handle_disconnect(int) {
    if (connected_.exchange(false)) LOGW(LOGN, "MQTT disconnected");
}

void MosquittoBus::handle_message(const std::string& topic, const std::string& payload) {
    if (!prefix_.empty() && ends_with(topic, "/config/changed") && on_config_changed_) {
        LOGI(LOGN, "config changed notification");
        notified_ += 1;
        on_config_changed_();
        return;
    }
    if (on_message_) on_message_(topic, payload);
}

void MosquittoBus::publish(const std::string& topic, const std::string& body, int qos) { try_publish(topic, body, qos); }

bool MosquittoBus::try_publish(const std::string& topic, const std::string& body, int qos) {
#ifdef AIBOX_HAVE_MOSQUITTO
    std::lock_guard<std::mutex> lk(mu_);
    if (!client_) return false;
    int rc = mosquitto_publish(client_.get(), nullptr, topic.c_str(), static_cast<int>(body.size()), body.data(), qos, false);
    if (rc == MOSQ_ERR_SUCCESS) {
        published_ += 1;
        return true;
    }
    dropped_ += 1;
    return false;
#else
    (void)topic;
    (void)body;
    (void)qos;
    return false;
#endif
}

}  // namespace aibox
