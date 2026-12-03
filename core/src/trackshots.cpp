#include "trackshots.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "annotate.hpp"
#include "liveview.hpp"

namespace aibox {

static const char* LOGN = "aibox.trackshots";

TrackShots::TrackShots(IEngine* engine, Send send, BoxAt box_at, CropParams crop_params, Signal& stop_event,
                       double snap_timeout)
    : engine_(engine),
      send_(std::move(send)),
      box_at_(std::move(box_at)),
      crop_params_(std::move(crop_params)),
      stop_(stop_event),
      snap_timeout_(snap_timeout) {}

TrackShots::~TrackShots() { join(); }

void TrackShots::start() { threads_.emplace_back([this] { work_loop(); }); }

void TrackShots::join() {
    q_cv_.notify_all();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
}

double TrackShots::score(const Obj& o) {
    const BBox b = o.frame_bbox();
    if (!(b.w > 0) || !(b.h > 0) || !(o.conf > 0) || !std::isfinite(o.conf)) return 0.0;
    double s = std::min(1.0, o.conf) * b.w * b.h;
    // touching the frame border: part of the object is missing from the crop
    if (b.x <= EDGE || b.y <= EDGE || b.x + b.w >= 1.0 - EDGE || b.y + b.h >= 1.0 - EDGE) s *= EDGE_PENALTY;
    return std::isfinite(s) ? s : 0.0;
}

void TrackShots::release_locked(Track& t) {
    if (t.req.empty()) return;
    if (engine_) engine_->discard_snap(t.req);
    t.req.clear();
    --held_;
}

// a finished track: its held snap goes to the worker (crop + post); nothing held = nothing more to send (the live
// shot, if any, stays the track's image)
void TrackShots::finish_locked(const std::string& cam, const TrackKey& key, Track& t) {
    t.done = true;
    if (t.req.empty()) {
        if (!t.sent && ++counts_["unsnapped"] <= 50)  // never a box worth a snap (held / zero score only)
            LOGI(LOGN, "track shot camera=%s %s#%d: ended without a snap (%d frames, %d held)", cam.c_str(),
                 key.cls.c_str(), key.track, t.seen, t.held);
        return;
    }
    send_locked(cam, key, t);
}

// the held snap to the worker (crop + post)
void TrackShots::send_locked(const std::string& cam, const TrackKey& key, Track& t) {
    Job job{cam, t.req, key, t.box, t.snap_ts, t.conf};
    bool full;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        full = queue_.size() >= QUEUE_MAX;
        if (!full) queue_.push_back(std::move(job));
    }
    if (full) {
        counts_["dropped"]++;
        release_locked(t);
        return;
    }
    t.req.clear();  // held until the worker took the snap (build)
    t.sent = true;
    q_cv_.notify_one();
}

// a new track needs a free slot: the finished track not displayed for the longest goes
bool TrackShots::make_room_locked(Cam& c) {
    if (c.tracks.size() < MAX_TRACKS) return true;
    auto oldest = c.tracks.end();
    for (auto it = c.tracks.begin(); it != c.tracks.end(); ++it)
        if (it->second.done && (oldest == c.tracks.end() || it->second.last < oldest->second.last)) oldest = it;
    if (oldest == c.tracks.end()) return false;
    c.tracks.erase(oldest);
    return true;
}

void TrackShots::observe(const std::string& cam, long long ts, const std::vector<const Obj*>& shown, double now) {
    std::lock_guard<std::mutex> lk(mu_);
    Cam& c = cams_[cam];
    c.seen = now;
    std::set<TrackKey> here;
    for (const Obj* o : shown) {
        const TrackKey key = o->key();
        if (o->track < 0 || !here.insert(key).second) continue;
        auto it = c.tracks.find(key);
        if (it == c.tracks.end()) {
            if (!make_room_locked(c)) {
                counts_["tracks_full"]++;
                continue;
            }
            it = c.tracks.emplace(key, Track{}).first;
            it->second.first = ts;
        }
        Track& t = it->second;
        t.last = ts;
        t.seen++;
        if (o->held) t.held++;
        if (t.done) continue;
        if (!o->held) {  // a held box is the tracker's prediction: not what the snap shows
            const double s = score(*o);
            // the first box worth it, then only a clearly better moment than the best so far (held or already sent)
            bool want = s > 0 && t.snaps < MAX_SNAPS &&
                        (t.best <= 0 || (s >= IMPROVE * t.best && std::llabs(ts - t.snap_ts) >= SNAP_GAP_MS));
            if (want && t.req.empty() && held_ >= MAX_HELD) {
                counts_["snap_cap"]++;
                want = false;
            }
            if (want && engine_) {
                std::string req = "shot-nx-" + safe_name(cam) + "-" + safe_name(key.cls) + "-" + std::to_string(key.track) +
                                  "-" + std::to_string(++n_);
                engine_->send_snap(cam, req);
                if (!t.req.empty())
                    engine_->discard_snap(t.req);  // the better moment replaces it
                else
                    ++held_;
                t.req = req;
                t.best = s;
                t.snap_ts = ts;
                t.box = o->frame_bbox();
                t.conf = o->conf;
                t.snaps++;
                counts_["snaps"]++;
            }
        }
        // Nx closes its track soon after the object leaves and then cuts its own image from the video (a wide frame,
        // "NO DATA" without recording): the best snap so far is sent while the track is still displayed, a clearly
        // better later one replaces it when the track ends
        if (!t.sent && !t.req.empty() && std::llabs(ts - t.first) >= LIVE_MS) {
            counts_["live"]++;
            send_locked(cam, key, t);
        }
        if (!t.req.empty() && std::llabs(ts - t.first) >= MAX_WAIT_MS) {  // displayed for long (parked): send now
            counts_["early"]++;
            finish_locked(cam, key, t);
        }
    }
    for (auto it = c.tracks.begin(); it != c.tracks.end();) {
        Track& t = it->second;
        const long long gone = here.count(it->first) ? 0 : std::llabs(ts - t.last);
        if (!t.done && gone >= GONE_MS) finish_locked(cam, it->first, t);
        // finished tracks stay a while: a track re-found under the same id gets no second shot
        if (t.done && gone >= DONE_KEEP_MS)
            it = c.tracks.erase(it);
        else
            ++it;
    }
}

void TrackShots::covered(const std::string& cam, const std::vector<TrackKey>& keys, long long ts) {
    std::lock_guard<std::mutex> lk(mu_);
    Cam& c = cams_[cam];
    for (const auto& key : keys) {
        if (key.track < 0) continue;
        auto it = c.tracks.find(key);
        if (it == c.tracks.end()) {
            if (!make_room_locked(c)) continue;
            it = c.tracks.emplace(key, Track{}).first;
            it->second.first = it->second.last = ts;
        }
        Track& t = it->second;
        if (t.done) continue;
        release_locked(t);
        t.done = true;
        counts_["covered"]++;
    }
}

void TrackShots::sweep(double now) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = cams_.begin(); it != cams_.end();) {
        if (now - it->second.seen < STALE_S) {
            ++it;
            continue;
        }
        for (auto& [key, t] : it->second.tracks)
            if (!t.done) finish_locked(it->first, key, t);
        it = cams_.erase(it);
    }
}

void TrackShots::retain(const std::set<std::string>& cams) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = cams_.begin(); it != cams_.end();) {
        if (cams.count(it->first)) {
            ++it;
            continue;
        }
        for (auto& [_, t] : it->second.tracks) release_locked(t);
        it = cams_.erase(it);
    }
}

std::optional<TrackShots::Job> TrackShots::pop_job() {
    std::lock_guard<std::mutex> lk(q_mu_);
    if (queue_.empty()) return std::nullopt;
    Job j = std::move(queue_.front());
    queue_.pop_front();
    return j;
}

void TrackShots::work_loop() {
    while (!stop_.is_set()) {
        std::optional<Job> job;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait_for(lk, std::chrono::milliseconds(500), [&] { return !queue_.empty() || stop_.is_set(); });
            if (queue_.empty()) continue;
            job = std::move(queue_.front());
            queue_.pop_front();
        }
        try {
            build(*job);
        } catch (const std::exception& e) {
            count("failed");
            LOGE(LOGN, "track shot camera=%s track=%d failed: %s", job->cam.c_str(), job->key.track, e.what());
        }
    }
    // stopping: the snaps of the tracks not built are released
    while (auto job = pop_job()) {
        if (engine_) engine_->discard_snap(job->req);
        std::lock_guard<std::mutex> lk(mu_);
        --held_;
    }
}

// the held snap -> the track's box in it (realigned as the event images: the box history at the snap's frame, else
// the scored box when the snap is that frame or next to it) -> object crop (crop_max_side, no label) -> aiboxd
bool TrackShots::build(const Job& job) {
    std::optional<Snap> snap = engine_ ? engine_->wait_snap(job.req, snap_timeout_) : std::nullopt;
    {
        std::lock_guard<std::mutex> lk(mu_);
        --held_;
    }
    std::string raw;
    const bool have = snap && snap->ok && snap->path && !snap->path->empty() && read_file(*snap->path, raw);
    if (snap && snap->path && !snap->path->empty()) unlink_quiet(*snap->path);
    if (!have) {
        count("no_snap");
        return false;
    }
    const long long ts = (snap->ts && *snap->ts) ? *snap->ts : job.ts;
    std::optional<BBox> box;
    if (snap->ts && *snap->ts && box_at_) box = box_at_(job.cam, {job.key}, *snap->ts);
    if (!box && std::llabs(ts - job.ts) <= BOX_FALLBACK_MS) {
        box = job.box;
        count("box_fallback");
    }
    if (!box) {
        count("no_box");
        return false;
    }
    auto [max_side, quality] = crop_params_ ? crop_params_() : std::make_pair(480, 88);
    auto jpeg = object_crop(raw, *box, std::nullopt, quality, max_side);
    if (!jpeg) {
        count("no_crop");
        return false;
    }
    if (!send_) {
        count("not_sent");
        return false;
    }
    json item = {{"camera_id", camera_key(job.cam)},
                 {"track_id", job.key.track},
                 {"cls", job.key.cls},
                 {"ts", ts},
                 {"bbox", BBox{py_round(box->x, 4), py_round(box->y, 4), py_round(box->w, 4), py_round(box->h, 4)}.to_json()},
                 {"conf", py_round(std::min(1.0, std::max(0.0, job.conf)), 3)},
                 {"image_base64", b64encode(*jpeg)}};
    try {
        send_(item);
    } catch (const std::exception& e) {
        long long n;
        {
            std::lock_guard<std::mutex> lk(mu_);
            n = ++counts_["failed"];
        }
        if (n <= 20 || n % 100 == 0)
            LOGW(LOGN, "track shot camera=%s track=%d not posted (%s); %lld failed so far", job.cam.c_str(),
                 job.key.track, e.what(), n);
        return false;
    }
    count("sent");
    return true;
}

void TrackShots::count(const char* k, long long n) {
    std::lock_guard<std::mutex> lk(mu_);
    counts_[k] += n;
}

size_t TrackShots::held() const {
    std::lock_guard<std::mutex> lk(mu_);
    return held_;
}

size_t TrackShots::tracks() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& [_, c] : cams_) n += c.tracks.size();
    return n;
}

json TrackShots::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    json out = json::object();
    for (const auto& [k, v] : counts_) out[k] = v;
    size_t n = 0;
    for (const auto& [_, c] : cams_) n += c.tracks.size();
    out["tracks"] = n;
    out["held"] = held_;
    return out;
}

}  // namespace aibox
