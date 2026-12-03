// Rule events -> engine snap -> annotated JPEG -> on-disk spool -> POST /api/v1/events with retry
// (port of runner/aibox_runner/events.py; same spool layout <spool>/{pending,sent,rejected}, so a spool written by
// the Python runner is uploaded by aibox-core and vice versa).
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "rules/base.hpp"

namespace aibox {

json build_payload(const Event& ev, const json& camera, const std::optional<std::string>& image_b64 = std::nullopt);

// a spooled event handed to the control plane
struct OutgoingEvent {
    std::string name;                      // spool name (safe source_event_id)
    json payload;                          // build_payload()
    std::string image;                     // event JPEG, "" = none
    std::string crop;                      // crop JPEG, "" = none
    std::string crop_label = "face_crop";  // face_crop | plate_crop | person_crop
    std::optional<std::string> best_shot;  // Nx best shot (RAM only)
};

class EventPipeline {
public:
    using Send = std::function<void(const OutgoingEvent& ev)>;  // throws ApiError on failure
    using CameraInfo = std::function<json(const std::string& camera_id)>;
    using BoxAt = std::function<std::optional<BBox>(const std::string& cam, const std::vector<TrackKey>& keys, long long ts)>;

    EventPipeline(const std::string& spool_dir, IEngine* engine, CameraInfo camera_info, Send send, Signal& stop_event,
                  double snap_timeout = 2.0, double retry_s = 10.0, int keep_sent = 200, int max_pending = 2000,
                  int jpeg_quality = 85, BoxAt box_at = nullptr);
    ~EventPipeline();

    void start();
    void join();
    // engine reader thread: request the snapshot now, queue the event for encoding
    void submit(const Event& ev);
    // snapshot -> realign -> image (see events.cpp: face shot / snapshot crop / overview) -> spool; returns the path
    std::string build(Event ev, const std::string& req);
    // one pass over the spool; false when idle or the API is down
    bool upload_pending();
    json metrics();

    void set_image_mode(const std::string& mode, int crop_max_side);
    // events.save_image (global) and events.jpeg_quality; a rule's config.save_image overrides the first
    void set_image_saving(bool save, int jpeg_quality);
    bool save_images() const { return save_images_.load(); }
    // the image decision of one event: its rule's override, else the global setting
    bool wants_image(const Event& ev) const { return ev.save_image.value_or(save_images_.load()); }
    // the camera's runtime config carries nx_best_shot (aiboxd: an Nx camera while the box is in Nx mode): its events
    // get an object crop for the Nx plugin even when the image is not stored (sent ephemeral, never spooled)
    bool best_shot_camera(const std::string& camera_id) const;
    std::string image_mode();
    // object crops (person_crop, Nx best shots): (crop_max_side, JPEG quality)
    std::pair<int, int> crop_params();
    // tests: take the next queued event without the encoder thread
    std::optional<std::pair<Event, std::string>> pop_queued();

    std::string pending_dir, sent_dir, rejected_dir;
    std::atomic<long long> created{0}, uploaded{0}, failed{0}, skipped{0}, no_image{0};
    std::atomic<long long> crop_fallback{0};  // person_crop events stored as the full frame (no crop possible)
    std::atomic<long long> image_off{0};      // events sent without an image (save_image off): no snap, no JPEG
    std::atomic<long long> best_shots{0};     // of those: Nx best shots made (RAM, uploaded ephemeral)
    std::atomic<long long> best_shot_none{0}; // of those: no crop possible (no face shot, no snap / box)
    std::atomic<long long> best_shot_dropped{0};  // best shots dropped unsent (too old / too many while the API is down)
    static constexpr size_t BEST_SHOT_MAX = 64;     // RAM bound of best shots waiting for upload (~40 KB each)
    static constexpr double BEST_SHOT_TTL_S = 120;  // = aiboxd's cache TTL: an older one is of no use to the plugin
    // tests: the best shot waiting for the upload of a spooled event (by spool name)
    std::optional<std::string> pending_best_shot(const std::string& name);

private:
    std::pair<std::optional<std::string>, std::optional<long long>> snapshot(const std::string& req);
    std::optional<BBox> box_at_wait(const Event& ev, const std::vector<TrackKey>& keys, long long ts, double wait_s = 0.6);
    // 1: the track was in the snapped frame (ev.bbox is its box there), 0: it was not, -1: unknown (no snap time,
    // no track, no box history)
    int realign(Event& ev, std::optional<long long> ts);
    void count(const std::string& k);
    static void trim(const std::string& folder, size_t keep);
    std::optional<std::string> best_shot_image(Event ev, const std::string& req, std::string& src);
    void keep_best_shot(const std::string& name, std::string jpeg);
    void drop_best_shot(const std::string& name);
    void encode_loop();
    void upload_loop();

    IEngine* engine_;
    CameraInfo camera_info_;
    Send send_;
    Signal& stop_;
    double snap_timeout_, retry_s_;
    size_t keep_sent_, max_pending_;
    int quality_;
    BoxAt box_at_;

    std::mutex cfg_mu_;
    std::string image_mode_ = "overview";
    int crop_max_side_ = 480;
    std::atomic<bool> save_images_{true};

    struct SnapCached {
        std::string data;
        std::optional<long long> ts;
        double at = 0.0;
    };
    std::mutex snap_cache_mu_;
    std::map<std::string, SnapCached> snap_cache_;
    std::mutex realign_mu_;
    std::map<std::string, long long> realign_;
    std::map<std::string, long long> images_;  // stored image kind (details.image.src) -> events

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::pair<Event, std::string>> queue_;
    static constexpr size_t QUEUE_MAX = 256;

    // Nx best shots waiting for their event's upload: RAM only (never spooled to the microSD), bounded by
    // BEST_SHOT_MAX / BEST_SHOT_TTL_S; spool name -> (JPEG, mono_s when made)
    std::mutex best_mu_;
    std::map<std::string, std::pair<std::string, double>> best_;

    Signal wake_;
    std::vector<std::thread> threads_;
};

// <dir>/*.json sorted by mtime (oldest first)
std::vector<std::string> list_json(const std::string& dir);

}  // namespace aibox
