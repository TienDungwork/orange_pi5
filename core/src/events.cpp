#include "events.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <memory>
#include <set>
#include <cmath>
#include <cstdio>

#include "annotate.hpp"
#include "api.hpp"

namespace aibox {

static const char* LOGN = "aibox.events";
static const char* CROP_SUFFIX = ".crop.jpg";

json build_payload(const Event& ev, const json& camera, const std::optional<std::string>& image_b64) {
    json cam = camera.is_object() ? camera : json::object();
    json code = get_or_null(cam, "code");
    json details = {{"title", ev.title},
                    {"rule_type", ev.rule_type},
                    {"track_id", ev.track ? json(*ev.track) : json()},
                    {"class", ev.cls ? json(*ev.cls) : json()},
                    {"confidence", py_round(std::min(1.0, std::max(0.0, ev.conf)), 4)},
                    {"bbox", ev.bbox ? ev.bbox->to_json() : json()},
                    {"extra", ev.extra}};
    json p = {{"source_event_id", source_event_id(ev)},
              {"camera_code", py_truthy(code) ? py_str(code) : ev.camera_id},
              {"ai_rule_id", ev.rule_id},
              {"event_type", ev.event_type},
              {"severity", ev.severity},
              {"occurred_at", iso_utc(ev.ts)},
              {"details", details}};
    if (image_b64 && !image_b64->empty()) p["image_base64"] = *image_b64;
    return p;
}

static long long mtime_ns(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
}

// *.json files of a folder, counted from the names only (metrics: no stat per file on the SD card)
static size_t count_json(const std::string& dir) {
    std::unique_ptr<DIR, int (*)(DIR*)> dir_h(opendir(dir.c_str()), &closedir);
    if (!dir_h) return 0;
    size_t n = 0;
    while (dirent* e = readdir(dir_h.get())) {
        const std::string name = e->d_name;
        n += name.size() > 5 && name[0] != '.' && ends_with(name, ".json");
    }
    return n;
}

std::vector<std::string> list_json(const std::string& dir) {
    std::vector<std::pair<long long, std::string>> files;
    std::unique_ptr<DIR, int (*)(DIR*)> dir_h(opendir(dir.c_str()), &closedir);
    DIR* d = dir_h.get();
    if (!d) return {};
    while (dirent* e = readdir(d)) {
        std::string n = e->d_name;
        if (n.size() > 5 && ends_with(n, ".json")) {
            std::string p = dir + "/" + n;
            long long t = mtime_ns(p);
            if (t >= 0) files.emplace_back(t, p);  // moved by the other thread meanwhile
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> out;
    for (auto& f : files) out.push_back(std::move(f.second));
    return out;
}

static std::string stem_of(const std::string& json_path) { return json_path.substr(0, json_path.size() - 5); }

// the spool files of one event: payload .json, annotated .jpg, optional face / plate crop
static std::vector<std::string> event_files(const std::string& json_path) {
    std::string s = stem_of(json_path);
    return {json_path, s + ".jpg", s + CROP_SUFFIX};
}

static std::string base_name(const std::string& p) {
    size_t i = p.rfind('/');
    return i == std::string::npos ? p : p.substr(i + 1);
}

EventPipeline::EventPipeline(const std::string& spool_dir, IEngine* engine, CameraInfo camera_info, Send send,
                             Signal& stop_event, double snap_timeout, double retry_s, int keep_sent, int max_pending,
                             int jpeg_quality, BoxAt box_at)
    : pending_dir(spool_dir + "/pending"),
      sent_dir(spool_dir + "/sent"),
      rejected_dir(spool_dir + "/rejected"),
      engine_(engine),
      camera_info_(std::move(camera_info)),
      send_(std::move(send)),
      stop_(stop_event),
      snap_timeout_(snap_timeout),
      retry_s_(retry_s),
      keep_sent_(static_cast<size_t>(keep_sent)),
      max_pending_(static_cast<size_t>(max_pending)),
      quality_(jpeg_quality),
      box_at_(std::move(box_at)) {
    for (const auto& d : {pending_dir, sent_dir, rejected_dir}) make_dirs(d);
}

EventPipeline::~EventPipeline() { join(); }

void EventPipeline::start() {
    threads_.emplace_back([this] { encode_loop(); });
    threads_.emplace_back([this] { upload_loop(); });
}

void EventPipeline::join() {
    q_cv_.notify_all();
    wake_.set();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
}

void EventPipeline::set_image_mode(const std::string& mode, int crop_max_side) {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    image_mode_ = mode;
    crop_max_side_ = crop_max_side;
}

void EventPipeline::set_image_saving(bool save, int jpeg_quality) {
    save_images_ = save;
    std::lock_guard<std::mutex> lk(cfg_mu_);
    quality_ = std::max(40, std::min(95, jpeg_quality));
}

std::string EventPipeline::image_mode() {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    return image_mode_;
}

std::pair<int, int> EventPipeline::crop_params() {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    // crops keep their sharper default (88) unless a lighter quality was chosen (events.jpeg_quality < 85)
    return {crop_max_side_, quality_ >= 85 ? 88 : quality_};
}

bool EventPipeline::best_shot_camera(const std::string& camera_id) const {
    if (!camera_info_) return false;
    json cam = camera_info_(camera_id);
    if (!cam.is_object()) return false;
    json v = get_or_null(cam, "nx_best_shot");
    return v.is_boolean() && v.get<bool>();
}

// ------------------------------------------------------------------ intake (engine reader thread)
void EventPipeline::submit(const Event& ev_in) {
    Event ev = ev_in;
    ev.save_image = wants_image(ev_in);  // resolved now: a setting changed later does not touch queued events
    if (!*ev.save_image) ev.image_off_by = ev_in.save_image.has_value() ? "rule" : "settings";
    // image off on an Nx camera (Nx mode): still a crop for the plugin's best shot. Only object events: a scene
    // event (no box, no track) has nothing to crop
    ev.best_shot = !*ev.save_image && (ev.bbox || ev.track || (ev.face_jpg && !ev.face_jpg->empty())) &&
                   best_shot_camera(ev.camera_id);
    std::string req;
    if (ev.best_shot) {
        if (ev.face_jpg && !ev.face_jpg->empty()) {
            // the face shot is the crop (the face that decided): no snapshot needed
            if (ev.shot && engine_) engine_->discard_snap(*ev.shot);
            ev.shot.reset();
        } else if (ev.shot) {
            req = *ev.shot;  // the best moment (plates), as in person_crop
        } else {
            req = "ev-" + safe_name(source_event_id(ev));
            if (engine_) engine_->send_snap(ev.camera_id, req);
        }
    } else if (!*ev.save_image) {
        // image saving off (events.save_image / the rule's save_image): no snap, no JPEG. A best-moment shot taken
        // before the setting changed is released
        if (ev.shot && engine_) engine_->discard_snap(*ev.shot);
        ev.shot.reset();
        ev.face_jpg.reset();
    } else if (ev.shot) {
        req = *ev.shot;  // snapped earlier at the best moment (already requested)
    } else {
        req = "ev-" + safe_name(source_event_id(ev));
        if (engine_) engine_->send_snap(ev.camera_id, req);  // snap the newest frame right now
    }
    bool dropped = false;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (queue_.size() >= QUEUE_MAX) {
            skipped++;
            dropped = true;
        } else {
            queue_.emplace_back(ev, req);
        }
    }
    if (dropped) {
        LOGW(LOGN, "event queue full, dropping rule=%s camera=%s", py_str(ev.rule_id).c_str(), ev.camera_id.c_str());
        if (engine_ && !req.empty()) engine_->discard_snap(req);  // the Python runner left the waiter + file behind
    }
    q_cv_.notify_one();
    LOGI(LOGN, "EVENT %s rule=%s camera=%s track=%s %s", ev.event_type.c_str(), py_str(ev.rule_id).c_str(),
         ev.camera_id.c_str(), ev.track ? std::to_string(*ev.track).c_str() : "None", ev.title.c_str());
}

std::optional<std::pair<Event, std::string>> EventPipeline::pop_queued() {
    std::lock_guard<std::mutex> lk(q_mu_);
    if (queue_.empty()) return std::nullopt;
    auto item = std::move(queue_.front());
    queue_.pop_front();
    return item;
}

// ------------------------------------------------------------------ encode
void EventPipeline::encode_loop() {
    while (!stop_.is_set()) {
        std::optional<std::pair<Event, std::string>> item;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait_for(lk, std::chrono::milliseconds(500), [&] { return !queue_.empty() || stop_.is_set(); });
            if (queue_.empty()) continue;
            item = std::move(queue_.front());
            queue_.pop_front();
        }
        try {
            build(item->first, item->second);
        } catch (const std::exception& e) {
            LOGE(LOGN, "failed to build event rule=%s camera=%s: %s", py_str(item->first.rule_id).c_str(),
                 item->first.camera_id.c_str(), e.what());
        }
    }
}

std::pair<std::optional<std::string>, std::optional<long long>> EventPipeline::snapshot(const std::string& req) {
    if (!engine_) return {std::nullopt, std::nullopt};
    {
        // a shot shared by several events (aioc: one evidence / vehicle frame for each violation code of a track,
        // a late violation reusing its plate event's frame): the engine hands the file over once
        std::lock_guard<std::mutex> lk(snap_cache_mu_);
        auto it = snap_cache_.find(req);
        if (it != snap_cache_.end()) return {it->second.data, it->second.ts};
    }
    auto snap = engine_->wait_snap(req, snap_timeout_);
    if (!snap || !snap->ok || !snap->path || snap->path->empty()) return {std::nullopt, std::nullopt};
    std::string data;
    bool ok = read_file(*snap->path, data);
    unlink_quiet(*snap->path);
    if (!ok) return {std::nullopt, std::nullopt};
    if (starts_with(req, "shot-")) {  // best-moment shots only (rule snaps): bounded, short-lived
        std::lock_guard<std::mutex> lk(snap_cache_mu_);
        const double now = mono_s();
        for (auto it = snap_cache_.begin(); it != snap_cache_.end();)
            it = now - it->second.at > 120.0 ? snap_cache_.erase(it) : std::next(it);
        while (snap_cache_.size() >= 16) {
            auto oldest = snap_cache_.begin();
            for (auto it = snap_cache_.begin(); it != snap_cache_.end(); ++it)
                if (it->second.at < oldest->second.at) oldest = it;
            snap_cache_.erase(oldest);
        }
        snap_cache_[req] = SnapCached{data, snap->ts, now};
    }
    return {data, snap->ts};
}

std::optional<BBox> EventPipeline::box_at_wait(const Event& ev, const std::vector<TrackKey>& keys, long long ts,
                                               double wait_s) {
    // the snap shows the newest decoded frame, which the detector may not have finished yet: wait for its boxes.
    // Only for a fresh snap: a frame older than that was processed long ago, its boxes are in the history or never
    // will be (it fell out of it). Waiting 0.6 s there made every event of a backlog cost 0.7 s, so the backlog only
    // grew (2026-11-25 pi5, 7 busy plate cameras: 1.4 events/s built, 97 % "track_not_in_frame", events dropped)
    if (ts > 0 && wall_ms() - ts > 1500) wait_s = 0.0;
    double deadline = mono_s() + wait_s;
    for (;;) {
        auto b = box_at_(ev.camera_id, keys, ts);
        if (b || mono_s() >= deadline || stop_.is_set()) return b;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
}

void EventPipeline::count(const std::string& k) {
    std::lock_guard<std::mutex> lk(realign_mu_);
    realign_[k]++;
}

int EventPipeline::realign(Event& ev, std::optional<long long> ts) {
    if (!ts || *ts == 0 || !box_at_) {
        count(box_at_ ? "no_snap_ts" : "off");
        return -1;
    }
    std::vector<TrackKey> keys = ev.keys;
    if (keys.empty() && ev.cls && !ev.cls->empty() && ev.track) keys.push_back({*ev.cls, *ev.track});
    if (keys.empty()) {
        count("no_track");
        return -1;
    }
    auto now_box = box_at_wait(ev, keys, *ts);
    count(now_box ? "ok" : "track_not_in_frame");
    if (!now_box) {
        long long n;
        {
            std::lock_guard<std::mutex> lk(realign_mu_);
            n = realign_["track_not_in_frame"];
        }
        if (n <= 20)
            LOGI(LOGN, "bbox realign: %s %d not in the snapped frame (snap ts %lld, event ts %lld, shot %s)",
                 keys[0].cls.c_str(), keys[0].track, *ts, ev.ts, ev.shot ? "True" : "False");
        if (!ev.shot && ev.bbox && std::llabs(*ts - ev.ts) > 500) {
            ev.bbox.reset();  // the track is not in the snapped frame (gone): no box on empty road
            ev.plate_box.reset();
        }
        return 0;
    }
    if (ev.plate_box && ev.plate_ts && *ev.plate_ts) {
        std::optional<BBox> then;
        for (const auto& k : keys) {
            auto b_now = box_at_(ev.camera_id, {k}, *ts);
            std::optional<BBox> b_then = b_now ? box_at_(ev.camera_id, {k}, *ev.plate_ts) : std::nullopt;
            if (b_then) {
                now_box = b_now;
                then = b_then;
                break;
            }
        }
        if (then && now_box && then->w > 0 && then->h > 0) {
            const BBox p = ev.plate_box.value();
            const BBox nb = now_box.value(), tb = then.value();
            double sx = nb.w / tb.w, sy = nb.h / tb.h;
            ev.plate_box = BBox{py_round(nb.x + (p.x - tb.x) * sx, 4), py_round(nb.y + (p.y - tb.y) * sy, 4),
                                py_round(p.w * sx, 4), py_round(p.h * sy, 4)};
        } else {
            ev.plate_box.reset();
        }
    }
    ev.bbox = now_box;
    return 1;
}

// Events about the scene rather than one object: their image is the annotated full frame in person_crop mode too
// (2026-11-20: a fire event stored an ~80x105 px upscaled crop of the flame box, useless to an operator; a crowd /
// queue / full-lot event is about the whole area). Intrusion too (2026-11-23, user): where the person is matters -
// the full frame with the restricted zone drawn and the person's box, not a crop of the person.
static bool scene_context(const Event& ev) {
    static const std::set<std::string> types = {"fire_smoke", "crowd_count", "parking_occupancy", "staff_absent",
                                                "intrusion"};
    if (types.count(ev.rule_type)) return true;
    return ev.rule_type == "queue" && !ev.track;  // the queue-length event (a person waiting too long is an object)
}

static bool vehicle_event(const Event& ev) {
    static const std::set<std::string> types = {"plate_recognition", "vehicle_access", "speed", "vehicle_detect",
                                                "illegal_parking"};
    return types.count(ev.rule_type) || (ev.cls && (*ev.cls == "car" || *ev.cls == "motorbike"));
}

// A snapshot crop worth storing: the (realigned) box is big enough, mostly inside the frame and - when it was realigned
// - about the size of the event's own box (a vehicle leaving at the frame edge gave a 226x11 px strip)
static bool crop_ok(const BBox& b, const BBox* event_box) {
    if (!(b.w >= 0.01 && b.h >= 0.01)) return false;
    const double vw = std::min(1.0, b.x + b.w) - std::max(0.0, b.x), vh = std::min(1.0, b.y + b.h) - std::max(0.0, b.y);
    if (vw <= 0 || vh <= 0 || vw * vh < 0.5 * b.w * b.h) return false;
    if (event_box && event_box->w > 0 && event_box->h > 0) {
        const double ra = (vw * vh) / (event_box->w * event_box->h);
        if (ra < 0.25 || ra > 4.0) return false;
    }
    return true;
}

// Event image (events.image):
//   person_crop  1. face events: the engine's head crop of the face that decided (ev.face_jpg, "face_shot") - it
//                   shows the recognised person at the moment of that face; the snapshot is the newest frame, up to
//                   ~2 s later, when the person may have turned, moved to the frame edge or left (2026-10-22 site:
//                   9 % of face events stored the full frame, ~5 % a crop of background / an edge sliver);
//                2. else the event box realigned to the snapshot, cropped from it ("snap_crop");
//                3. else (no crop, no box: the track is not in the snapped frame) the annotated full frame, recorded
//                   as "overview_fallback" (counted, logged, details.image.src) - never silently; scene events (no
//                   object: staff absent, parking full, an overstay) and scene-context events (fire / smoke, crowd,
//                   queue length, parking occupancy) are the annotated frame ("overview").
//                A snapshot crop is only made of a plausible box (big enough, mostly inside the frame, about the size
//                of the event's box: crop_ok); a vehicle only from a frame it is known to be in (its best-moment shot,
//                the snapped frame's boxes) - else "overview_fallback" (2026-11-20: crops of empty road, a 226x11 strip).
//                Plate events: the vehicle crop (the plate box is dropped, as in the Python runner).
//   overview     the annotated snapshot ("overview"); the "face_crop" media is the face shot when there is one,
//                else the head cut from the snapshot box.
// details.image = {src, view ("crop" | "full_frame"), face_ts, snap_ts} records which one was stored.
// Image saving off (events.save_image / the rule's config.save_image = never): the event is sent with all its
// details and details.image = {src: "off"}; no snapshot is read, no JPEG encoded or spooled, no media attached.
// Nx best shot (ev.best_shot, image off): the event is exactly the image-off event above; only the object crop
// (person_crop style, crop_max_side, no label: Nx shows its own attributes) is kept in RAM and uploaded with it as
// an ephemeral media item (aiboxd stores it as the event crop in Nx mode, drops it in web mode). Nothing else is
// encoded (no annotated frame).
std::string EventPipeline::build(Event ev, const std::string& req) {
    if (!wants_image(ev)) {
        std::optional<std::string> best;
        std::string best_src;
        if (ev.best_shot) {
            try {
                best = best_shot_image(ev, req, best_src);
            } catch (const std::exception& e) {
                LOGE(LOGN, "best shot failed: %s", e.what());
            }
            if (best) best_shots++;
            else best_shot_none++;
        } else if (!req.empty() && engine_) {
            engine_->discard_snap(req);  // a snap requested before the setting changed
        }
        image_off++;
        {
            std::lock_guard<std::mutex> lk(realign_mu_);
            images_["off"]++;
            if (ev.best_shot) images_["best_shot:" + (best ? best_src : std::string("none"))]++;
        }
        json payload = build_payload(ev, camera_info_ ? camera_info_(ev.camera_id) : json());
        payload["details"]["image"] = {{"src", "off"}};
        if (!ev.image_off_by.empty()) payload["details"]["image"]["off_by"] = ev.image_off_by;
        std::string name = safe_name(payload["source_event_id"].get<std::string>());
        if (best) keep_best_shot(name, std::move(*best));  // before the JSON: the uploader may pick it up at once
        if (!write_file_atomic(pending_dir, name + ".json", dumps(payload)))
            throw std::runtime_error("cannot write " + pending_dir + "/" + name + ".json");
        created++;
        trim(pending_dir, max_pending_);
        wake_.set();
        return pending_dir + "/" + name + ".json";
    }
    auto [raw, snap_ts] = snapshot(req);
    std::string mode;
    int max_side, quality;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        mode = image_mode_;
        max_side = crop_max_side_;
        quality = quality_;
    }
    // crops keep their sharper default (88) unless a lighter quality was chosen (events.jpeg_quality < 85)
    const int crop_q = quality >= 85 ? 88 : quality;
    const bool shot = ev.face_jpg && !ev.face_jpg->empty();
    // a scene event (staff absent, parking full / free, a vehicle overstay...) has no object box: its image is the
    // annotated frame in either mode (the Python runner's behaviour), not a "fallback"
    const bool scene = !ev.bbox && !ev.track;
    if (shot && ev.face_ts && box_at_) {  // the box of the face's own frame (the shot), not the newest known one
        std::vector<TrackKey> keys = ev.keys;
        if (keys.empty() && ev.cls && !ev.cls->empty() && ev.track) keys.push_back({*ev.cls, *ev.track});
        if (!keys.empty())
            if (auto b = box_at_(ev.camera_id, keys, *ev.face_ts)) ev.bbox = b;
    }
    const std::optional<BBox> event_box = ev.bbox;
    int found = -1;
    if (raw && !(shot && mode == "person_crop")) {  // the snapshot is drawn on: its box must be the snapped one
        try {
            found = realign(ev, snap_ts);
        } catch (const std::exception& e) {
            LOGE(LOGN, "bbox realign failed: %s", e.what());
        }
    }
    std::optional<std::string> jpeg;
    std::string src;
    if (mode == "person_crop") {
        // only the person / object: the event image is the crop, nothing else is stored. No text on a crop
        // (2026-11-23: "person 1402478087" written over the person): the name / plate / type is the event title and
        // details next to the image
        const std::optional<std::string> crop_label;
        if (shot) {
            jpeg = shot_image(*ev.face_jpg, crop_label, crop_q, max_side);
            if (jpeg) src = "face_shot";
            else LOGE(LOGN, "face shot decode failed");
        }
        const bool context = scene || scene_context(ev);
        // a vehicle is cropped only from a frame it is known to be in (its best-moment shot / the snapped frame's
        // boxes): the newest frame of a vehicle event is often empty road (it left before the event was decided)
        const BBox* ref = (found == 1 && event_box) ? &*event_box : nullptr;
        const bool may_crop = !context && ev.bbox && crop_ok(*ev.bbox, ref) && !(vehicle_event(ev) && found == 0);
        if (!jpeg && raw && may_crop) {
            jpeg = object_crop(*raw, *ev.bbox, crop_label, crop_q, max_side);
            if (jpeg) src = "snap_crop";
            else LOGE(LOGN, "object crop failed");
        }
        if (jpeg) {
            ev.crop = false;
            ev.plate_box.reset();
        } else if (raw && context) {
            src = "overview";
        } else if (raw) {
            long long n = ++crop_fallback;
            if (n <= 20 || n % 100 == 0)
                LOGW(LOGN, "person_crop: no crop for %s rule=%s camera=%s track=%s (no face shot, %s): storing the full "
                     "frame (%lld so far)", ev.event_type.c_str(), py_str(ev.rule_id).c_str(), ev.camera_id.c_str(),
                     ev.track ? std::to_string(*ev.track).c_str() : "None",
                     ev.bbox ? "no usable snapshot crop" : "track not in the snapped frame", n);
            src = "overview_fallback";
        }
    }
    if (raw && !jpeg) {
        jpeg = annotate(*raw, ev, quality);
        if (!jpeg) {
            LOGE(LOGN, "annotate failed; sending the raw snapshot");
            jpeg = raw;
        }
        if (src.empty()) src = "overview";
    } else {
        no_image++;  // as the Python runner (also counts person_crop images)
    }
    std::optional<std::string> crop;
    std::string crop_label = "face_crop";
    if (ev.crop && shot) {
        crop = shot_image(*ev.face_jpg, std::nullopt, crop_q, 256);
    }
    if (!crop && raw && ev.crop && ev.bbox) {
        crop = head_crop(*raw, *ev.bbox, crop_q, 256, ev.cls && *ev.cls == "head");
    } else if (!crop && ev.plate_jpg && !ev.plate_jpg->empty()) {
        crop = *ev.plate_jpg;  // the plate exactly as read (aioc: the engine's warped plate)
        crop_label = "plate_crop";
    } else if (!crop && raw && ev.plate_box) {
        crop = plate_crop(*raw, *ev.plate_box);
        crop_label = "plate_crop";
    }
    if (!src.empty()) {
        std::lock_guard<std::mutex> lk(realign_mu_);
        images_[src]++;
    }
    json payload = build_payload(ev, camera_info_ ? camera_info_(ev.camera_id) : json());
    // view: what the stored image shows - the whole annotated frame or a crop of the object / face
    if (!src.empty())
        payload["details"]["image"] = {{"src", src},
                                       {"view", (src == "snap_crop" || src == "face_shot") ? "crop" : "full_frame"},
                                       {"face_ts", ev.face_ts ? json(*ev.face_ts) : json()},
                                       {"snap_ts", snap_ts ? json(*snap_ts) : json()}};
    if (crop) payload["_crop_label"] = crop_label;
    std::string name = safe_name(payload["source_event_id"].get<std::string>());
    if (jpeg) write_file(pending_dir + "/" + name + ".jpg", *jpeg);
    if (crop) write_file(pending_dir + "/" + name + CROP_SUFFIX, *crop);
    // atomic: the uploader never sees half a file
    if (!write_file_atomic(pending_dir, name + ".json", dumps(payload)))
        throw std::runtime_error("cannot write " + pending_dir + "/" + name + ".json");
    created++;
    trim(pending_dir, max_pending_);
    wake_.set();
    return pending_dir + "/" + name + ".json";
}

// the crop of a best-shot event, from the frame it was decided on: the face shot, else the event box realigned to
// the snapshot (the plate's best-moment shot, or the newest frame) and cut from it. ev is a copy: the realigned box
// is for the crop only, the event keeps its own box (as any image-off event)
std::optional<std::string> EventPipeline::best_shot_image(Event ev, const std::string& req, std::string& src) {
    const auto [max_side, crop_q] = crop_params();
    std::optional<std::string> jpeg;
    if (ev.face_jpg && !ev.face_jpg->empty()) {
        jpeg = shot_image(*ev.face_jpg, std::nullopt, crop_q, max_side);
        if (jpeg) src = "face_shot";
        else LOGE(LOGN, "best shot: face shot decode failed");
    }
    if (jpeg) {
        if (!req.empty() && engine_) engine_->discard_snap(req);
        return jpeg;
    }
    if (req.empty()) return std::nullopt;
    auto [raw, snap_ts] = snapshot(req);
    if (!raw) return std::nullopt;
    try {
        realign(ev, snap_ts);
    } catch (const std::exception& e) {
        LOGE(LOGN, "bbox realign failed: %s", e.what());
    }
    if (!ev.bbox) return std::nullopt;  // the track is not in the snapped frame: no crop of empty road
    jpeg = object_crop(*raw, *ev.bbox, std::nullopt, crop_q, max_side);
    if (jpeg) src = "snap_crop";
    else LOGE(LOGN, "best shot: object crop failed");
    return jpeg;
}

void EventPipeline::keep_best_shot(const std::string& name, std::string jpeg) {
    std::lock_guard<std::mutex> lk(best_mu_);
    const double now = mono_s();
    for (auto it = best_.begin(); it != best_.end();) {
        if (now - it->second.second > BEST_SHOT_TTL_S) {
            it = best_.erase(it);
            best_shot_dropped++;
        } else {
            ++it;
        }
    }
    while (best_.size() >= BEST_SHOT_MAX) {  // the API is down: the oldest goes (the plugin gave up on it long ago)
        auto oldest = std::min_element(best_.begin(), best_.end(),
                                       [](const auto& a, const auto& b) { return a.second.second < b.second.second; });
        best_.erase(oldest);
        best_shot_dropped++;
    }
    best_[name] = {std::move(jpeg), now};
}

void EventPipeline::drop_best_shot(const std::string& name) {
    std::lock_guard<std::mutex> lk(best_mu_);
    best_.erase(name);
}

std::optional<std::string> EventPipeline::pending_best_shot(const std::string& name) {
    std::lock_guard<std::mutex> lk(best_mu_);
    auto it = best_.find(name);
    if (it == best_.end() || mono_s() - it->second.second > BEST_SHOT_TTL_S) return std::nullopt;
    return it->second.first;
}

// ------------------------------------------------------------------ upload (oldest first)
void EventPipeline::upload_loop() {
    while (!stop_.is_set()) {
        if (!upload_pending()) {
            wake_.wait(1.0);
            wake_.clear();
        }
    }
}

bool EventPipeline::upload_pending() {
    auto files = list_json(pending_dir);
    if (files.empty() || !send_) return false;
    for (const auto& path : files) {
        if (stop_.is_set()) return false;
        try {
            std::string text;
            if (!read_file(path, text)) throw std::runtime_error("cannot read " + path);
            const std::string st = stem_of(path);
            OutgoingEvent out;
            out.name = base_name(st);
            out.payload = json::parse(text);  // throws json::parse_error -> rejected (resending cannot succeed)
            json lab = get_or_null(out.payload, "_crop_label");
            out.payload.erase("_crop_label");
            if (py_truthy(lab)) out.crop_label = py_str(lab);
            read_file(st + ".jpg", out.image);
            read_file(st + CROP_SUFFIX, out.crop);
            out.best_shot = pending_best_shot(out.name);
            send_(out);
        } catch (const std::exception& exc) {
            const auto* api = dynamic_cast<const ApiError*>(&exc);
            bool bad_payload = dynamic_cast<const json::exception*>(&exc) != nullptr;
            if (api && api->status_code && *api->status_code == 409) {  // duplicate source_event_id: already stored
                LOGI(LOGN, "event %s already stored (409)", base_name(stem_of(path)).c_str());
            } else {
                failed++;
                if ((api && !api->retryable()) || bad_payload) {
                    std::string body = api ? api->body : "";
                    std::string err = stem_of(path) + ".error.txt";
                    LOGE(LOGN, "event rejected by API (%s): %s -> %s/%s", exc.what(), body.c_str(), rejected_dir.c_str(),
                         base_name(path).c_str());
                    write_file(err, std::string(exc.what()) + "\n" + body + "\n");
                    auto fl = event_files(path);
                    fl.push_back(err);
                    for (const auto& p : fl)
                        if (file_exists(p)) std::rename(p.c_str(), (rejected_dir + "/" + base_name(p)).c_str());
                    drop_best_shot(base_name(stem_of(path)));
                    continue;
                }
                LOGW(LOGN, "event upload failed (%s); %zu pending, retry in %.0fs", exc.what(), files.size(), retry_s_);
                stop_.wait(retry_s_);
                return false;
            }
        }
        uploaded++;
        drop_best_shot(base_name(stem_of(path)));
        for (const auto& p : event_files(path))
            if (file_exists(p)) std::rename(p.c_str(), (sent_dir + "/" + base_name(p)).c_str());
        trim(sent_dir, keep_sent_);
    }
    return true;
}

void EventPipeline::trim(const std::string& folder, size_t keep) {
    auto files = list_json(folder);  // oldest first; files gone meanwhile are skipped
    if (files.size() <= keep) return;
    for (size_t i = 0; i < files.size() - keep; ++i)
        for (const auto& p : event_files(files[i])) unlink_quiet(p);
}

json EventPipeline::metrics() {
    json realign = json::object(), images = json::object();
    {
        std::lock_guard<std::mutex> lk(realign_mu_);
        for (const auto& [k, v] : realign_) realign[k] = v;
        for (const auto& [k, v] : images_) images[k] = v;
    }
    return {{"created", created.load()},     {"uploaded", uploaded.load()},
            {"failed", failed.load()},       {"skipped", skipped.load()},
            {"no_image", no_image.load()},   {"image_off", image_off.load()},
            {"best_shots", best_shots.load()}, {"best_shot_none", best_shot_none.load()},
            {"best_shot_dropped", best_shot_dropped.load()},
            {"save_images", save_images_.load()}, {"pending", count_json(pending_dir)},
            {"rejected", count_json(rejected_dir)}, {"realign", realign}, {"images", images}};
}

}  // namespace aibox
