#include "vms/vms_plane.hpp"

#include <unistd.h>

#include <future>
#include <thread>

namespace aibox::vms {

static const char* LOGN = "aibox.vms";

namespace {

class BusPublisher final : public Publisher {
public:
    explicit BusPublisher(MosquittoBus& b) : b_(b) {}
    bool publish(const std::string& topic, const std::string& body, int qos) override {
        return b_.try_publish(topic, body, qos);
    }
    bool connected() override { return b_.connected(); }

private:
    MosquittoBus& b_;
};

class S3Uploader final : public Uploader {
public:
    explicit S3Uploader(S3Config c) : c_(std::move(c)) {}
    PutResult put(const std::string& key, const std::string& jpeg) override { return c_.put(key, jpeg); }

private:
    S3Client c_;
};

std::string default_client_id() {
    char hn[256] = {0};
    if (gethostname(hn, sizeof hn - 1) != 0) hn[0] = 0;
    return std::string("aibox_edge_") + safe_name(hn);
}

}  // namespace

VmsPlane::VmsPlane(VmsSettings s, Publisher* bus, Uploader* s3) : s_(std::move(s)), dir_(s_), bus_(bus), s3_(s3) {
    if (!bus_) {
        own_bus_ = std::make_unique<MosquittoBus>(s_.mqtt_host, s_.mqtt_port, s_.mqtt_user, s_.mqtt_pass, "", nullptr,
                                                  true, s_.client_id.empty() ? default_client_id() : s_.client_id);
        for (const auto& t : dir_.subscriptions()) own_bus_->add_subscription(t, 1);
        own_bus_->set_message_handler([this](const std::string& t, const std::string& p) { on_message(t, p); });
        own_pub_ = std::make_unique<BusPublisher>(*own_bus_);
        bus_ = own_pub_.get();
    }
    if (!s3_) {
        own_s3_ = std::make_unique<S3Uploader>(
            S3Config{s_.s3_endpoint, s_.s3_bucket, s_.s3_region, s_.s3_access_key, s_.s3_secret_key});
        s3_ = own_s3_.get();
    }
    LOGI(LOGN, "central mode: VMS broker %s:%d, organization %s, zones [%zu], S3 %s, send_mode %d%s",
         s_.mqtt_host.c_str(), s_.mqtt_port, s_.organization_id.c_str(), s_.zone_ids.size(), s_.s3_endpoint.c_str(),
         s_.send_mode, s_.dry_run ? ", DRY RUN (nothing is sent)" : "");
    if (s_.organization_id.empty() && s_.zone_ids.empty()) LOGE(LOGN, "VMS_ORG_ID / VMS_ZONE_IDS not set: no cameras");
    if (s_.s3_secret_key.empty() && !s_.dry_run) LOGW(LOGN, "VMS_S3_SECRET_KEY not set: events go without images");
}

VmsPlane::~VmsPlane() { close(); }

void VmsPlane::start() {
    if (own_bus_) own_bus_->start();
    if (s_.bbox_max_delay_s > 0 && !s_.dry_run) {
        pacer_ = std::make_unique<BboxPacer>(s_.bbox_max_delay_s, [this](const std::string& t, const std::string& b) {
            if (bus_->publish(t, b, 0)) bbox_sent_++;
        });
        pacer_->start();
        pacing_ = true;
    }
}

void VmsPlane::close() {
    pacing_ = false;
    if (pacer_) pacer_->stop();
    if (own_bus_) own_bus_->close();
}

void VmsPlane::on_message(const std::string& topic, const std::string& payload) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (first_msg_ < 0) first_msg_ = mono_s();
    }
    config_msgs_++;
    if (dir_.on_message(topic, payload) && on_change_) on_change_();
}

json VmsPlane::get_config() {
    std::unique_lock<std::mutex> lk(mu_);
    if (base_.is_null()) {
        std::string text;
        if (!read_file(s_.base_config, text)) throw ApiError("central base config missing: " + s_.base_config);
        json b = json::parse(text, nullptr, false);
        if (b.is_discarded() || !b.is_object()) throw ApiError("central base config unreadable: " + s_.base_config);
        base_ = b;
        std::string ids;
        if (!s_.state_dir.empty() && read_file(s_.state_dir + "/vms_ids.json", ids)) {
            json j = json::parse(ids, nullptr, false);
            if (j.is_object())
                for (auto it = j.begin(); it != j.end(); ++it)
                    if (it->is_number_integer()) ids_[it.key()] = it->get<long long>();
        }
    }
    if (!dir_.has_cameras()) throw ApiError("waiting for the VMS camera list");
    if (const double wait = first_msg_ + SETTLE_S - mono_s(); wait > 0 && !s_.state_dir.empty()) {
        lk.unlock();  // the bus thread keeps filling the directory meanwhile
        std::this_thread::sleep_for(std::chrono::duration<double>(wait));
        lk.lock();
    }
    const size_t known = ids_.size();
    json cfg = dir_.runtime_config(base_, ids_);
    if (ids_.size() != known && !s_.state_dir.empty()) {
        json j = json::object();
        for (const auto& [k, v] : ids_) j[k] = v;
        if (!write_file_atomic(s_.state_dir, "vms_ids.json", dumps(j))) LOGW(LOGN, "cannot save vms_ids.json");
    }
    return cfg;
}

bool VmsPlane::upload(const std::string& name, const RuleRef& ref, const OutgoingEvent& ev, ImageKeys& keys) {
    const auto [snap_cat, crop_cat] = image_categories(ref);
    const bool use_crop = !ev.crop.empty() && (ref.module != "PLATE" || ev.crop_label == "plate_crop");
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = planned_.find(name);
        if (it == planned_.end()) {
            const std::time_t now = std::time(nullptr);
            ImageKeys k;
            if (!ev.image.empty()) k.snapshot = object_key(snap_cat, ref.camera_vms_id, now);
            if (use_crop) k.crop = object_key(crop_cat, ref.camera_vms_id, now);
            it = planned_.emplace(name, k).first;
        }
        keys = it->second;
    }
    if (s_.dry_run) return true;
    auto put = [this](const std::string& key, const std::string& jpeg) { return s3_->put(key, jpeg); };
    std::future<PutResult> crop;
    if (keys.crop) crop = std::async(std::launch::async, put, *keys.crop, std::cref(ev.crop));
    PutResult snap{true, 200, ""};
    if (!keys.snapshot.empty()) snap = put(keys.snapshot, ev.image);
    PutResult cr{true, 200, ""};
    if (crop.valid()) cr = crop.get();
    auto final_fail = [](const PutResult& r) { return !r.ok && r.status >= 400 && r.status < 500; };  // key / rights
    if (final_fail(snap)) keys.snapshot.clear();
    if (final_fail(cr)) keys.crop.reset();
    if (final_fail(snap) || final_fail(cr)) image_errors_++;
    return (snap.ok || final_fail(snap)) && (cr.ok || final_fail(cr));
}

void VmsPlane::publish_event(const OutgoingEvent& ev) {
    const std::string rid = py_str(get_or_null(ev.payload, "ai_rule_id"));
    const auto ref = dir_.rule_ref(rid);
    if (!ref) {  // a rule of an older config: its camera / zone is gone from the VMS
        skipped_++;
        LOGW(LOGN, "event %s: rule %s is not in the VMS config any more, dropped", ev.name.c_str(), rid.c_str());
        return;
    }
    ImageKeys keys;
    if (!upload(ev.name, *ref, ev, keys)) {
        int n;
        {
            std::lock_guard<std::mutex> lk(mu_);
            n = ++image_failed_[ev.name];
        }
        if (n < IMAGE_RETRIES) throw ApiError("snapshot upload failed");  // retryable: same keys next pass
        LOGW(LOGN, "event %s: snapshot upload failed %d times, sent without the image", ev.name.c_str(), n);
        image_errors_++;
        keys = {};
    }
    const auto msg = encode_event(ev.payload, *ref, s_.organization_id, keys);
    auto forget = [&] {
        std::lock_guard<std::mutex> lk(mu_);
        planned_.erase(ev.name);
        image_failed_.erase(ev.name);
    };
    if (!msg) {
        skipped_++;
        forget();
        return;
    }
    const std::string body = dumps(msg->body);
    if (s_.dry_run) {
        LOGI(LOGN, "[dry-run] %s %s", msg->topic.c_str(), body.c_str());
    } else {
        if (!bus_->connected() || !bus_->publish(msg->topic, body, 1)) throw ApiError("VMS MQTT not connected");
        LOGD(LOGN, "sent %s camera=%s %s", msg->topic.c_str(), ref->camera_code.c_str(), ev.name.c_str());
    }
    sent_++;
    forget();
}

void VmsPlane::publish_live(const std::string& camera_id, const json& payload) {
    const auto cam = dir_.camera(camera_id);
    if (!cam) return;
    VmsMessage m;
    std::optional<json> mid;
    double mid_pts = 0;
    const json ts = get_or_null(payload, "timestamp");
    const double pts = ts.is_number() ? ts.get<double>() : wall_s();
    {
        std::lock_guard<std::mutex> lk(mu_);
        json smoothed = payload;
        smoothed["bounding_boxes"] = smooth_[camera_id].apply(get_or_null(payload, "bounding_boxes"), pts);
        m = encode_bbox(smoothed, *cam, s_.organization_id);  // the zone test on the smoothed box (VMS app)
        const bool has = !m.body["detections"].empty();
        LiveState& st = live_[camera_id];
        const double now = mono_s();
        // rate cap (a frame a bit early still counts: 20 fps frames vs a 20 fps cap); "no detections" sent once
        if (has ? now - st.last < 0.8 / s_.bbox_fps : !st.had) return;
        const double gap = pts - st.last_pts;
        if (pacing_ && has && st.had && gap > 0.065 && gap < 0.2) {  // a sampling hole: a half-way frame first
            mid = midpoint_bbox(st.last_body, m.body);
            mid_pts = st.last_pts + gap / 2;
        }
        st.last = now;
        st.had = has;
        st.last_pts = pts;
        st.last_body = m.body;
    }
    if (s_.dry_run) return;
    if (pacing_) {
        if (mid) pacer_->push(camera_id, mid_pts, m.topic, dumps(*mid));
        pacer_->push(camera_id, pts, m.topic, dumps(m.body));
    }
    else if (bus_->publish(m.topic, dumps(m.body), 0))
        bbox_sent_++;
}

json VmsPlane::metrics() {
    return {{"connected", bus_->connected()},  {"events_sent", sent_.load()},     {"events_skipped", skipped_.load()},
            {"image_errors", image_errors_.load()}, {"bbox_sent", bbox_sent_.load()}, {"config_msgs", config_msgs_.load()},
            {"cameras", dir_.cameras().size()},  {"dry_run", s_.dry_run},
            {"bbox_superseded", pacer_ ? pacer_->superseded() : 0}};
}

}  // namespace aibox::vms
