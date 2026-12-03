#include "scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include "cpu_model.hpp"
#include "helmet_gate.hpp"
#include "image.hpp"
#include "lazybuf.hpp"
#include "models/face.hpp"
#include "osd.hpp"
#include "models/stub.hpp"
#include "smooth.hpp"
#include "track_stage.hpp"
#include "models/plate.hpp"
#include "models/yolo_det.hpp"

namespace aibox {

// frames per second a detector runs at on a camera: the camera's model_fps for it, else (lowfps) the manifest fps,
// else 0 = every decoded frame
static double model_rate(const CamConfig& cfg, const ModelSpec& s) {
    auto it = cfg.model_fps.find(s.id);
    if (it != cfg.model_fps.end() && it->second > 0) return it->second;
    return s.stage == "lowfps" ? s.fps : 0.0;
}

static bool known_type(const std::string& t) {
    return t == "yolo_det" || t == "face_det" || t == "embedding" || t == "ocr_ctc" || t == "classify" ||
           t == "plate_det" || t == "plate_kpt" || t == "plate_ocr" || t == "vehicle_attr" || t == "crop_det";
}

// ------------------------------------------------------------------ per-camera tracking state (post worker only)
struct FaceBest {                                // best good head crop of a track in the current window
    std::shared_ptr<CropItem> item;
    std::shared_ptr<ModelRt> m;
    float score = 0;
    double t0 = 0, last = 0;                       // window start / last update (ms, mono)
};

struct CamPost {
    std::map<std::string, TrackStage<>> trackers;  // detector -> its trackers (track ids unique per box)
    std::map<std::string, FaceBest> face_best;     // "<face model>/<model>/<class>/<track>" -> best crop (head boxes)
    std::map<std::string, double> crop_last;       // "<crop model>/<model>/<class>/<track>" -> last run (ms)
    // "<plate_det / plate_kpt model>/<model>/<class>/<track>" -> the track's plate reads (pacing, budget, queue priority)
    std::map<std::string, std::shared_ptr<PlateTrack>> plates;
    // vehicle_attr model -> its once-per-track gate (keys "<detector>/<class>/<track>"; crops resized to the input)
    std::map<std::string, AttrGate<std::shared_ptr<CropItem>>> attr;
    // vehicle_attr eligibility (attr_zone_only): "<detector>/<class>/<track>" -> last frame (mono ms) it was listed
    std::map<std::string, double> attr_ok;
    // helmet chain entry model -> the motorbike tracks' near-the-camera windows (keys "<detector>/<class>/<track>")
    std::map<std::string, HelmetGate> helmet;
    std::map<std::string, double> lowfps_last;     // stub lowfps model -> last run (ms)
    struct Carry { double t = 0, fps = 0; json objs = json::array(); };
    std::map<std::string, Carry> carry;            // detector -> its objects of the last frame it ran on
    double last_prune = 0;
};

struct PostItem {
    std::shared_ptr<Camera> cam;
    JobPtr job;
    std::string model_id;
    std::shared_ptr<ModelRt> m;  // null = skipped
    OutBuf* buf = nullptr;
    int index = 0, anchors = 0, zp = 0;
    float scale = 1;
    const NpuGraph* g = nullptr;  // the graph that produced buf (owned by m->net)
};

// ------------------------------------------------------------------ post worker (fixed per camera: keeps frame order)
class PostWorker {
public:
    PostWorker(Scheduler& s, const Options& o) : s_(s), o_(o) { th_ = std::thread([this] { loop(); }); }
    ~PostWorker() {
        { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
        cv_.notify_all();
        th_.join();
    }
    void push(PostItem&& it) {
        { std::lock_guard<std::mutex> g(mu_); q_.push_back(std::move(it)); }
        cv_.notify_one();
    }
    size_t queued() {
        std::lock_guard<std::mutex> g(mu_);
        return q_.size();
    }

private:
    void loop() {
        double last_flush = mono_ms();
        for (;;) {
            PostItem it;
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                it = std::move(q_.front());
                q_.pop_front();
            }
            Camera& c = *it.cam;
            Job& j = *it.job;
            Job::Res& r = j.res[it.model_id];
            if (it.buf && it.m) {
                const ModelSpec& s = it.m->spec;
                const int N = int(s.classes.size());
                std::vector<char> allowed;
                auto f = j.cfg->classes.find(s.id);
                if (f != j.cfg->classes.end()) {
                    allowed.assign(size_t(N), 0);
                    for (auto& name : f->second)
                        for (int k = 0; k < N; ++k) if (s.classes[k] == name) allowed[k] = 1;
                }
                const float conf = std::min(o_.det_conf, j.cfg->conf);
                const Letterbox lb = make_letterbox(c.sw, c.sh, s.in_w, s.in_h);
                int bi, ci, oi;
                if (it.g && s.out_format == "yolox_int8" && yolox_outs(*it.g, N, it.anchors, bi, oi, ci)) {
                    const NpuOut& rq = it.g->outs[size_t(bi)];
                    const NpuOut& oq = it.g->outs[size_t(oi)];
                    const NpuOut& cq = it.g->outs[size_t(ci)];
                    const int8_t* base = it.buf->data.data();
                    const size_t A = size_t(it.anchors), i = size_t(it.index);
                    yolox_decode(base + rq.offset + i * 4 * A, rq, base + oq.offset + i * A, oq,
                                 base + cq.offset + i * N * A, cq, it.anchors, N, s.in_w, s.in_h, conf, o_.nms_iou,
                                 allowed, lb, c.sw, c.sh, r.dets);
                } else if (it.g && yolo_dfl_outs(*it.g, N, it.anchors, bi, ci)) {  // yolo11_dfl_int8
                    const NpuOut& bq = it.g->outs[size_t(bi)];
                    const NpuOut& cq = it.g->outs[size_t(ci)];
                    const int8_t* base = it.buf->data.data();
                    yolo_dfl_decode(base + bq.offset + size_t(it.index) * 64 * it.anchors, bq,
                                    base + cq.offset + size_t(it.index) * N * it.anchors, cq, it.anchors, N, s.in_w,
                                    s.in_h, conf, o_.nms_iou, allowed, lb, c.sw, c.sh, r.dets);
                } else {
                    const int8_t* p = it.buf->data.data() + size_t(it.index) * (4 + N) * it.anchors;
                    yolo_decode(p, it.anchors, N, it.scale, it.zp, s.in_w, s.in_h, conf, o_.nms_iou, allowed, lb, c.sw,
                                c.sh, r.dets);
                }
                r.m = it.m;
                --it.buf->refs;
            }
            if (--j.remaining > 0) continue;
            for (auto& done : c.complete(j)) process(c, *done);
            const double now = mono_ms();
            if (lat_.size() >= 64 || (!lat_.empty() && now - last_flush > 1000)) {
                s_.add_latencies(lat_);
                last_flush = now;
            }
        }
    }

    void crop_hooks(Camera& c, CamPost& st, const CamConfig& cfg, const Job& job, const std::string& det_key,
                    const std::string& cls, int track, const Det& box, bool good = true) {
        const double interval_ms = 1000 * (cfg.crop_interval_s >= 0 ? cfg.crop_interval_s : o_.crop_interval_s);
        // The core's per-class track lists gate the face and plate crops only: skip_crop = identity already known to
        // the runner (no face det / embedding), crop_only = inside the zone of a function reading this class (plates).
        // Vehicle attributes ignore both: every car track of a camera running vehicle_attr is classified once
        // (attr_gate.hpp), whether or not its plate is read.
        const bool listed_out = c.skip_track(cls, track) || !c.crop_allowed(cls, track);
        for (auto& mid : cfg.models) {
            auto m = s_.model(mid);
            if (!m || !m->loaded || m->spec.stage != "crop" || !m->spec.after.empty()) continue;
            if (std::find(m->spec.crop_of.begin(), m->spec.crop_of.end(), cls) == m->spec.crop_of.end()) continue;
            const std::string& ty = m->spec.type;
            if (ty == "vehicle_attr" && (m->crop_npu || m->cpu)) {  // NPU graph or runtime cpu
                // server_aioc: attributes only for vehicles whose plate is read - a track the core listed for plate
                // crops (crop_only: in the PLATE zone) once stays eligible; no list for the class = every track.
                // --attr-all: every track of the class (pi6 behaviour)
                if (o_.attr_zone_only) {
                    const std::string ak = det_key + "/" + std::to_string(track);
                    if (c.crop_allowed(cls, track)) st.attr_ok[ak] = job.fr->t_mono;
                    else if (!st.attr_ok.count(ak)) continue;
                }
                attr_offer(c, st, job, m, det_key, cls, track, box);
                continue;
            }
            if (listed_out) continue;
            if (m->crop_npu) {
                if (ty == "face_det") {
                    if (!good) continue;  // head detector: "bad" head (turned away / occluded) has no usable face
                    // a person box needs its height for a usable head; a head box is the head itself
                    const float min_px = cls == "person" ? o_.crop_min_person_px : o_.crop_min_person_px / 5.f;
                    if (box.y2 - box.y1 < min_px) continue;
                } else if (ty == "plate_det" || ty == "plate_kpt") {  // plate locators: same gate, queue, chain
                    if (std::min(box.x2 - box.x1, box.y2 - box.y1) < o_.plate_min_vehicle_px) continue;
                } else {
                    continue;  // embedding / plate_ocr: fed by the model they run after
                }
            }
            const double now = job.fr->t_mono;
            if (m->crop_npu && (ty == "plate_det" || ty == "plate_kpt")) {  // plate_gate.hpp: per-track interval + read budget
                auto& pt = st.plates[mid + "/" + det_key + "/" + std::to_string(track)];
                if (!pt) pt = std::make_shared<PlateTrack>();
                pt->touched = now;
                PlatePolicy pol;
                pol.interval_ms = 1000 * (cfg.plate_interval_s > 0 ? cfg.plate_interval_s : o_.plate_interval_s);
                pol.max_tries = o_.plate_max_tries;
                pol.max_reads = o_.plate_max_reads;
                pol.backoff_ms = 1000 * o_.plate_backoff_s;
                if (!plate_due(pol, *pt, now)) continue;
                const int n = plate_take(*pt, now);
                if (o_.plate_roi_aioc) {
                    // server_aioc plate ROI: the box with y2 + 10 px (of a 1080-line frame), expanded 30 % (15 % a side)
                    Det r = box;
                    r.y2 += 10.f * float(c.sh) / 1080.f;
                    const float ew = 0.15f * (r.x2 - r.x1), eh = 0.15f * (r.y2 - r.y1);
                    r.x1 -= ew; r.x2 += ew; r.y1 -= eh; r.y2 += eh;
                    queue_box_crop(c, job, m, cls, track, box, 0.f, pt, n, &r);
                } else {
                    queue_box_crop(c, job, m, cls, track, box, 0.05f, pt, n);
                }
                continue;
            }
            if (m->crop_npu && ty == "face_det" && cls != "person" && o_.face_window_s > 0) {
                // head boxes: keep the best (highest score) good head crop of the window, send one per window
                FaceBest& g = st.face_best[mid + "/" + det_key + "/" + std::to_string(track)];
                if (!g.item || box.score > g.score) {
                    auto it = face_item(c, job, cls, track, box);
                    if (it) { g.item = std::move(it); g.score = box.score; }
                }
                if (g.t0 == 0) g.t0 = now;
                g.m = m;
                g.last = now;
                continue;  // sent by flush_face_best() when the window is over
            }
            double& last = st.crop_last[mid + "/" + det_key + "/" + std::to_string(track)];
            double wait_ms = interval_ms;
            if (m->crop_npu && m->spec.type == "face_det") {  // back-off for tracks whose crops show no face
                const int misses = s_.crop_misses(c.id + "/" + cls + "/" + std::to_string(track), now);
                if (misses > 0)
                    wait_ms = std::min(std::max(interval_ms, 1000 * o_.crop_backoff_max_s), interval_ms * double(1 << std::min(misses, 8)));
            }
            if (last > 0 && now - last < wait_ms) continue;
            last = now;
            if (m->crop_npu && ty == "face_det") queue_face_crop(c, job, m, cls, track, box);
            else if (m->crop_npu) queue_box_crop(c, job, m, cls, track, box, 0.05f);
            else run_crop_chain(c, cfg, *m, cls, track, job, box, 0);
        }
    }

    // The whole track box, padded by `pad` of its size on each side (clamped to the frame), copied from the decoded
    // frame and queued to a box-crop model (plate_det / plate_kpt; crop.cpp).
    // plate locators: pt = the track's plate state, try_n = this crop's try index (queue priority, attr fields).
    // region: the area to cut instead of box + pad (frame pixels, clamped); vbox stays the detection box
    void queue_box_crop(Camera& c, const Job& job, const std::shared_ptr<ModelRt>& m, const std::string& cls,
                        int track, const Det& box, float pad, std::shared_ptr<PlateTrack> pt = nullptr, int try_n = 0,
                        const Det* region = nullptr) {
        const Det& rb = region ? *region : box;
        const float bw = rb.x2 - rb.x1, bh = rb.y2 - rb.y1;
        const int x0 = std::clamp(int(rb.x1 - pad * bw), 0, c.sw - 1), y0 = std::clamp(int(rb.y1 - pad * bh), 0, c.sh - 1);
        const int x1 = std::clamp(int(rb.x2 + pad * bw), x0 + 1, c.sw), y1 = std::clamp(int(rb.y2 + pad * bh), y0 + 1, c.sh);
        if (x1 - x0 < 8 || y1 - y0 < 8) return;
        auto it = std::make_shared<CropItem>();
        it->cam = c.id;
        it->cls = cls;
        it->track = track;
        it->ts = job.fr->t_epoch;
        it->cfg = job.cfg;
        job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, y1 - y0, it->img);
        it->iw = x1 - x0;
        it->ih = y1 - y0;
        it->ox = float(x0);
        it->oy = float(y0);
        it->fw = c.sw;
        it->fh = c.sh;
        if (pt) {
            it->prio = 0;  // set from try_n / reads in crop_push
            it->ptrack = std::move(pt);
            it->try_n = try_n;
            it->vbox[0] = box.x1; it->vbox[1] = box.y1; it->vbox[2] = box.x2; it->vbox[3] = box.y2;
        }
        ++s_.crop_queued_;
        s_.crop_push(m, std::move(it));
    }

    AttrPolicy attr_policy() const {
        AttrPolicy p;
        p.min_px = float(o_.vehicle_attr_min_px);
        p.min_conf = o_.vehicle_attr_min_conf;
        p.good_px = float(o_.vehicle_attr_good_px);
        p.settle_ms = 1000 * o_.vehicle_attr_settle_s;
        p.max_wait_ms = 1000 * o_.vehicle_attr_max_wait_s;
        p.retry_conf = o_.vehicle_attr_retry_conf;
        p.retry_area = o_.vehicle_attr_retry_area;
        p.retry_gap_ms = 1000 * o_.vehicle_attr_retry_gap_s;
        p.max_tries = o_.vehicle_attr_max_tries;
        p.end_ms = 1000 * o_.vehicle_attr_end_s;
        p.end_min_px = float(o_.vehicle_attr_end_min_px);
        p.max_held = o_.vehicle_attr_held;
        return p;
    }

    // helmet samples (helmet_gate.hpp): the camera's entry model of the helmet chain = a crop-stage classify (bike
    // filter) model of motorbikes, else the crop_det (helmet detector) of motorbikes itself - also when its manifest
    // "after" (the filter) is not one of the camera's models: the bike filter is optional
    std::shared_ptr<ModelRt> helmet_entry(const CamConfig& cfg) {
        std::shared_ptr<ModelRt> det;
        for (auto& mid : cfg.models) {
            auto m = s_.model(mid);
            if (!m || !m->loaded || !m->crop_npu || m->spec.stage != "crop") continue;
            if (std::find(m->spec.crop_of.begin(), m->spec.crop_of.end(), "motorbike") == m->spec.crop_of.end()) continue;
            if (m->spec.type == "classify" && m->spec.after.empty()) return m;
            if (m->spec.type == "crop_det" &&
                (m->spec.after.empty() ||
                 std::find(cfg.models.begin(), cfg.models.end(), m->spec.after) == cfg.models.end()))
                det = m;
        }
        return det;
    }

    struct Moto {
        std::string key;
        int track;
        Det box;
    };

    // this frame's live motorbike tracks -> their near-the-camera windows; a sample = the bike box (bike filter
    // input) + its top 50 % (helmet detector input, from the full-resolution frame) + the frame's other motorbikes
    void helmet_hooks(Camera& c, CamPost& st, const Job& job, const std::vector<Moto>& motos) {
        auto m = helmet_entry(*job.cfg);
        if (!m) return;
        HelmetGate& g = st.helmet.try_emplace(m->spec.id).first->second;
        const double now = job.fr->t_mono;
        const float fw = float(c.sw), fh = float(c.sh);
        for (const Moto& mo : motos) {
            const Det& b = mo.box;
            const HelmetGate::Step step = g.offer(mo.key, b.x1, b.y1, b.x2, b.y2, c.sw, c.sh, now);
            if (step == HelmetGate::Step::Closed) {
                emit({{"t", "attr"}, {"cam", c.id}, {"track", mo.track}, {"cls", "motorbike"}, {"kind", "helmet_window"},
                      {"ts", job.fr->t_epoch}, {"model", m->spec.id}, {"closed", true}, {"samples", g.samples(mo.key)}});
                continue;
            }
            if (step != HelmetGate::Step::Sample) continue;
            const int x0 = std::clamp(int(b.x1), 0, c.sw - 1), y0 = std::clamp(int(b.y1), 0, c.sh - 1);
            const int x1 = std::clamp(int(std::ceil(b.x2)), x0 + 1, c.sw), y1 = std::clamp(int(std::ceil(b.y2)), y0 + 1, c.sh);
            const int yh = std::max(y0 + 1, y0 + (y1 - y0) / 2);  // top 50 % of the bike box
            auto it = std::make_shared<CropItem>();
            it->cam = c.id;
            it->cls = "motorbike";
            it->track = mo.track;
            it->ts = job.fr->t_epoch;
            it->cfg = job.cfg;
            it->fw = c.sw;
            it->fh = c.sh;
            it->try_n = g.samples(mo.key);
            it->vbox[0] = b.x1; it->vbox[1] = b.y1; it->vbox[2] = b.x2; it->vbox[3] = b.y2;
            it->others = json::array();
            for (const Moto& o : motos)
                if (o.track != mo.track)
                    it->others.push_back({{"track", o.track},
                                          {"box", {r4(o.box.x1 / fw), r4(o.box.y1 / fh), r4(o.box.x2 / fw), r4(o.box.y2 / fh)}}});
            if (m->spec.type == "classify") {
                job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, y1 - y0, it->img);
                it->iw = x1 - x0;
                it->ih = y1 - y0;
                it->ox = float(x0);
                it->oy = float(y0);
                job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, yh - y0, it->img2);
                it->iw2 = x1 - x0;
                it->ih2 = yh - y0;
                it->ox2 = float(x0);
                it->oy2 = float(y0);
            } else {  // no bike filter: the top half straight to the helmet detector
                job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, yh - y0, it->img);
                it->iw = x1 - x0;
                it->ih = yh - y0;
                it->ox = float(x0);
                it->oy = float(y0);
            }
            ++s_.crop_queued_;
            s_.crop_push(m, std::move(it));
        }
    }

    // vehicle_attr (attr_gate.hpp): this frame's detection of a car track goes to the track's gate, which copies a
    // crop (attr_item) only when the box becomes the track's candidate; flush_attr() sends it.
    void attr_offer(Camera& c, CamPost& st, const Job& job, const std::shared_ptr<ModelRt>& m,
                    const std::string& det_key, const std::string& cls, int track, const Det& box) {
        auto& g = st.attr.try_emplace(m->spec.id, attr_policy(), &s_.attr_held_).first->second;
        const AttrBox b{box.x1, box.y1, box.x2, box.y2, box.score, false};
        g.offer(det_key + "/" + std::to_string(track), b, c.sw, c.sh, job.fr->t_mono,
                [&] { return attr_item(c, job, m->spec, cls, track, box); });
    }

    // The car box +5 % each side (clamped), plain-stretched to the model input (as the pi5 ALPR: no letterbox).
    // Only the resized crop is kept (240x240 RGB = 173 KB), not the region. null when too small.
    std::shared_ptr<CropItem> attr_item(Camera& c, const Job& job, const ModelSpec& s, const std::string& cls,
                                        int track, const Det& box) {
        const float pad = 0.05f, bw = box.x2 - box.x1, bh = box.y2 - box.y1;
        const int x0 = std::clamp(int(box.x1 - pad * bw), 0, c.sw - 1), y0 = std::clamp(int(box.y1 - pad * bh), 0, c.sh - 1);
        const int x1 = std::clamp(int(box.x2 + pad * bw), x0 + 1, c.sw), y1 = std::clamp(int(box.y2 + pad * bh), y0 + 1, c.sh);
        if (x1 - x0 < 8 || y1 - y0 < 8 || s.in_w <= 0 || s.in_h <= 0) return nullptr;
        std::vector<uint8_t> region;
        job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, y1 - y0, region);
        auto it = std::make_shared<CropItem>();
        it->cam = c.id;
        it->cls = cls;
        it->track = track;
        it->ts = job.fr->t_epoch;
        it->cfg = job.cfg;
        it->img.resize(size_t(s.in_w) * s.in_h * 3);
        resize_rgb(region.data(), x1 - x0, y1 - y0, it->img.data(), s.in_w * 3, s.in_w, s.in_h);
        it->iw = s.in_w;
        it->ih = s.in_h;
        it->ox = float(x0);
        it->oy = float(y0);
        it->fw = c.sw;
        it->fh = c.sh;
        it->vbox[0] = box.x1; it->vbox[1] = box.y1; it->vbox[2] = box.x2; it->vbox[3] = box.y2;
        return it;
    }

    // Windows that are over / tracks that ended: their crop goes to the model (CPU worker queue or NPU crop queue).
    void flush_attr(CamPost& st, double now) {
        for (auto git = st.attr.begin(); git != st.attr.end(); ++git) {
            const std::string& mid = git->first;
            std::shared_ptr<ModelRt> m;  // looked up when something is sent
            git->second.poll(now, [&](AttrGate<std::shared_ptr<CropItem>>::Send&& snd) {
                if (!m) m = s_.model(mid);
                snd.crop->ares = snd.res;
                snd.crop->try_n = snd.try_n;
                if (!m || !m->loaded || !(m->cpu || m->crop_npu)) {  // model gone / reloading: never ran
                    snd.res->conf = 0.f;
                    return;
                }
                ++s_.crop_queued_;
                if (m->cpu) m->cpu->push(std::move(snd.crop), snd.try_n > 0);
                else s_.crop_push(m, std::move(snd.crop));
            });
        }
    }

    // Windows that are over (or tracks gone): their best head crop goes to the face detector.
    void flush_face_best(CamPost& st, double now) {
        const double win = 1000 * o_.face_window_s;
        for (auto it = st.face_best.begin(); it != st.face_best.end();) {
            FaceBest& g = it->second;
            if (now - g.t0 >= win) {
                if (g.item && g.m && g.m->loaded) {
                    ++s_.crop_queued_;
                    s_.crop_push(g.m, std::move(g.item));
                }
                it = st.face_best.erase(it);
            } else {
                ++it;
            }
        }
    }

    void queue_face_crop(Camera& c, const Job& job, const std::shared_ptr<ModelRt>& m, const std::string& cls,
                         int track, const Det& box) {
        auto it = face_item(c, job, cls, track, box);
        if (!it) return;
        ++s_.crop_queued_;
        s_.crop_push(m, std::move(it));
    }

    // Head + upper body of a person box (top 55 %, 5 % above, widened 15 %), or a head box with a margin, copied
    // from the decoded frame for the face detector (crop.cpp). null when too small.
    std::shared_ptr<CropItem> face_item(Camera& c, const Job& job, const std::string& cls, int track, const Det& box) {
        const float bw = box.x2 - box.x1, bh = box.y2 - box.y1, cx = (box.x1 + box.x2) / 2;
        int x0, x1, y0, y1;
        if (cls == "person") {  // head + shoulders: top 55 % of the person box
            const float w = bw * 1.15f;
            x0 = std::clamp(int(std::floor(cx - w / 2)), 0, c.sw - 1);
            x1 = std::clamp(int(std::ceil(cx + w / 2)), x0 + 1, c.sw);
            y0 = std::clamp(int(std::floor(box.y1 - 0.05f * bh)), 0, c.sh - 1);
            y1 = std::clamp(int(std::ceil(box.y1 + 0.55f * bh)), y0 + 1, c.sh);
        } else {  // a head box: the head with a margin (the face detector wants some context around the face)
            const float side = std::max(bw, bh) * 1.4f, cy = (box.y1 + box.y2) / 2;
            x0 = std::clamp(int(std::floor(cx - side / 2)), 0, c.sw - 1);
            x1 = std::clamp(int(std::ceil(cx + side / 2)), x0 + 1, c.sw);
            y0 = std::clamp(int(std::floor(cy - side / 2)), 0, c.sh - 1);
            y1 = std::clamp(int(std::ceil(cy + side / 2)), y0 + 1, c.sh);
        }
        if (x1 - x0 < 8 || y1 - y0 < 8) return nullptr;
        auto it = std::make_shared<CropItem>();
        it->cam = c.id;
        it->cls = cls;
        it->track = track;
        it->ts = job.fr->t_epoch;
        it->cfg = job.cfg;
        job.fr->region_rgb(c.sw, c.sh, x0, y0, x1 - x0, y1 - y0, it->img);
        it->iw = x1 - x0;
        it->ih = y1 - y0;
        it->ox = float(x0);
        it->oy = float(y0);
        it->fw = c.sw;
        it->fh = c.sh;
        it->pcx = cx;
        it->pw = bw;
        return it;
    }

    void run_crop_chain(Camera& c, const CamConfig& cfg, ModelRt& m, const std::string& cls, int track, const Job& job,
                        const Det& box, int depth) {
        std::vector<uint8_t> rgb_tmp;  // NV12 frames: the whole frame in RGB (stub models only)
        for (auto& a : stub_run_crop(m, c.id, track, job.fr->rgb(c.sw, c.sh, rgb_tmp), c.sw, c.sh, box)) {
            // envelope of every attr: t, cam, track, cls (the track's reported class), kind
            a["t"] = "attr";
            a["cam"] = c.id;
            a["track"] = track;
            a["cls"] = cls;
            if (!a.contains("kind")) a["kind"] = m.spec.type;
            emit(a);
        }
        if (depth >= 3) return;
        for (auto& mid : cfg.models) {  // models fed by this one ("after")
            auto n = s_.model(mid);
            if (n && n->loaded && !n->crop_npu && n->spec.stage == "crop" && n->spec.after == m.spec.id)
                run_crop_chain(c, cfg, *n, cls, track, job, box, depth + 1);
        }
    }

    // tracker replay data (engine/tests/track_replay.cpp): one line per frame and detector, the decoder's boxes
    // {"t":mono ms,"ts":epoch ms,"w","h","k":"<model>","c":[class names],"d":[[x1,y1,x2,y2,score,channel],...]}
    void dump_dets(Camera& c, const std::string& model, const std::vector<std::string>& classes, double t,
                   long long ts, const std::vector<Det>& dets) {
        const std::string path = o_.dump_dets + "/" + c.id + ".jsonl";
        if (FILE* f = std::fopen(path.c_str(), "a")) {
            std::fprintf(f, "{\"t\":%.1f,\"ts\":%lld,\"w\":%d,\"h\":%d,\"k\":\"%s\",\"c\":%s,\"d\":[", t, ts, c.sw, c.sh,
                         model.c_str(), json(classes).dump().c_str());
            for (size_t i = 0; i < dets.size(); ++i)
                std::fprintf(f, "%s[%.1f,%.1f,%.1f,%.1f,%.3f,%d]", i ? "," : "", dets[i].x1, dets[i].y1, dets[i].x2,
                             dets[i].y2, dets[i].score, dets[i].cls);
            std::fputs("]}\n", f);
            std::fclose(f);
        }
    }

    void process(Camera& c, Job& job) {
        if (c.removed) return;
        if (!c.post_state) c.post_state = std::make_shared<CamPost>();
        CamPost& st = *static_cast<CamPost*>(c.post_state.get());
        const CamConfig& cfg = *job.cfg;
        const double now = job.fr->t_mono;
        json objs = json::array();
        std::set<std::string> ran;  // detectors with a result on this frame
        std::vector<Moto> motos;    // live motorbike tracks of this frame (helmet samples)
        for (auto& id : job.needs) {
            auto rit = job.res.find(id);
            if (rit == job.res.end() || !rit->second.m) continue;  // skipped (model reloaded/failed)
            ran.insert(id);
            const size_t first_obj = objs.size();
            const ModelSpec& s = rit->second.m->spec;
            const auto& dets = rit->second.dets;
            auto f = cfg.classes.find(id);
            if (!o_.dump_dets.empty()) dump_dets(c, id, s.classes, now, job.fr->t_epoch, dets);
            TrackStage<>& stage = st.trackers.try_emplace(id, o_).first->second;
            for (const TrackObj& t : stage.step(dets, s.classes, f != cfg.classes.end() ? &f->second : nullptr, now,
                                                cfg.conf, c.sw, c.sh)) {
                const std::string& cls = s.classes[size_t(t.cls)];
                json o = track_json(t, cls, c.sw, c.sh);
                bool good = true;
                // the class of this frame's matched detection (the track keeps its first class for life; the
                // core votes a vehicle's class per frame, server_aioc PlateRecognizer)
                if (!t.held && t.ch >= 0 && size_t(t.ch) < s.classes.size()) o["dcls"] = s.classes[size_t(t.ch)];
                if (!s.quality.empty()) {  // which channel (good / bad) the matched detection came from
                    good = t.ch >= 0 && s.quality[size_t(t.ch)] == "good";
                    o["good"] = good;
                }
                objs.push_back(std::move(o));
                // crops (face / plate) from this frame's detection box: the smoothed one trails a moving vehicle
                // and cut off its back (where the plate is)
                if (!t.held) {
                    const Det raw{t.raw[0], t.raw[1], t.raw[2], t.raw[3], t.score, t.cls};
                    crop_hooks(c, st, cfg, job, id + "/" + cls, cls, t.track, raw, good);
                    if (cls == "motorbike") motos.push_back({id + "/" + cls + "/" + std::to_string(t.track), t.track, raw});
                }
            }
            CamPost::Carry& cr = st.carry[id];
            cr.t = now;
            cr.fps = model_rate(cfg, s);
            cr.objs = json::array();
            for (size_t q = first_obj; q < objs.size(); ++q) cr.objs.push_back(objs[q]);
        }
        // Detectors that skipped this frame (their own model_fps is below the camera's): their tracks of the last frame
        // they ran on stand in, as held boxes without this-frame detection boxes (rules treat them like coasting
        // tracks: presence yes, line crossing / new detections no), so a person does not blink out of a 20 fps stream
        // on every 4th frame because coco6 runs at 15. Nothing to carry once the model is gone or stopped running.
        for (auto cit = st.carry.begin(); cit != st.carry.end();) {
            if (ran.count(cit->first)) { ++cit; continue; }
            const bool used = std::find(cfg.models.begin(), cfg.models.end(), cit->first) != cfg.models.end();
            if (!used || now - cit->second.t > carry_ms(cit->second.fps)) { cit = st.carry.erase(cit); continue; }
            for (const json& o : cit->second.objs) {
                json h = o;
                h["held"] = true;
                for (const char* k : {"rx", "ry", "rw", "rh"}) h.erase(k);
                objs.push_back(std::move(h));
            }
            ++cit;
        }
        // lowfps placeholders (non-detector types) at the model fps
        for (auto& mid : cfg.models) {
            auto m = s_.model(mid);
            if (!m || !m->loaded || m->detector || m->spec.stage != "lowfps") continue;
            double& last = st.lowfps_last[mid];
            if (last > 0 && now - last < 1000.0 / m->spec.fps) continue;
            last = now;
            std::vector<uint8_t> rgb_tmp;
            for (auto& a : stub_run_frame(*m, c.id, job.fr->rgb(c.sw, c.sh, rgb_tmp), c.sw, c.sh)) emit(a);
        }
        if (!st.face_best.empty()) flush_face_best(st, now);  // head windows that are over
        if (!st.attr.empty()) flush_attr(st, now);            // vehicle_attr views ready / car tracks ended
        if (!motos.empty()) helmet_hooks(c, st, job, motos);  // motorbikes near the camera: helmet samples
        if (osd_enabled(c.id)) {  // annotated video out: these boxes on this very frame
            std::vector<OsdBox> ob;
            ob.reserve(objs.size());
            for (const json& o : objs) {
                const float x = o.value("x", 0.f) * float(c.sw), y = o.value("y", 0.f) * float(c.sh);
                ob.push_back({x, y, x + o.value("w", 0.f) * float(c.sw), y + o.value("h", 0.f) * float(c.sh),
                              o.value("cls", ""), o.value("track", 0), o.value("held", false)});
            }
            osd_frame(c.id, job.fr, c.sw, c.sh, std::move(ob));
        }
        emit({{"t", "boxes"}, {"cam", c.id}, {"ts", job.fr->t_epoch}, {"w", c.dec.w}, {"h", c.dec.h}, {"objs", std::move(objs)}});
        ++c.processed;
        lat_.push_back(mono_ms() - job.fr->t_mono);

        if (now - st.last_prune > 5000) {  // drop trackers of models no longer used, stale crop timers
            st.last_prune = now;
            for (auto it = st.trackers.begin(); it != st.trackers.end();) {
                const bool used = std::find(cfg.models.begin(), cfg.models.end(), it->first) != cfg.models.end();
                it = used ? std::next(it) : st.trackers.erase(it);
            }
            for (auto it = st.crop_last.begin(); it != st.crop_last.end();)
                it = (now - it->second > 30000) ? st.crop_last.erase(it) : std::next(it);
            for (auto it = st.plates.begin(); it != st.plates.end();)
                it = (now - it->second->touched > 30000) ? st.plates.erase(it) : std::next(it);
            for (auto& [mid, hg] : st.helmet) hg.prune(now);
            for (auto it = st.attr_ok.begin(); it != st.attr_ok.end();)
                it = (now - it->second > 30000) ? st.attr_ok.erase(it) : std::next(it);
            for (auto it = st.attr.begin(); it != st.attr.end();) {  // gates of models the camera no longer runs
                const bool used = std::find(cfg.models.begin(), cfg.models.end(), it->first) != cfg.models.end();
                it = used ? std::next(it) : st.attr.erase(it);  // releases its held crops
            }
        }
        size_t tracks = 0, ema = 0, attr_tracks = 0;
        for (auto& [k, ts] : st.trackers) { tracks += ts.n_tracks(); ema += ts.n_state(); }
        for (auto& [k, g] : st.attr) attr_tracks += g.size();
        c.n_trackers = uint32_t(st.trackers.size());
        c.n_tracks = uint32_t(tracks);
        c.n_ema = uint32_t(ema);
        c.n_face_best = uint32_t(st.face_best.size());
        c.n_crop_last = uint32_t(st.crop_last.size() + st.plates.size() + attr_tracks);
    }

    Scheduler& s_;
    const Options& o_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PostItem> q_;
    bool stop_ = false;
    std::vector<double> lat_;
    std::thread th_;
};

// ------------------------------------------------------------------ scheduler
Scheduler::Scheduler(const Options& o) : o_(o) {}
Scheduler::~Scheduler() { stop(); }

void Scheduler::start() {
    for (int i = 0; i < std::max(1, o_.post_threads); ++i) workers_.push_back(std::make_unique<PostWorker>(*this, o_));
    for (int i = 0; i < std::max(1, o_.npu_threads); ++i) npu_threads_.emplace_back([this, i] { npu_loop(i); });
    crop_thread_ = std::thread([this] { crop_loop(); });
    started_ = true;
}

void Scheduler::stop() {
    if (!started_) return;
    started_ = false;
    std::vector<std::shared_ptr<ModelRt>> ms;
    {
        std::lock_guard<std::mutex> g(models_mu_);
        for (auto& [id, m] : models_) ms.push_back(m);
    }
    for (auto& m : ms) stop_model(m);
    rq_cv_.notify_all();
    for (auto& t : npu_threads_) if (t.joinable()) t.join();
    npu_threads_.clear();
    {
        std::lock_guard<std::mutex> g(crop_mu_);
        crop_stop_ = true;
    }
    crop_cv_.notify_all();
    if (crop_thread_.joinable()) crop_thread_.join();
    {
        std::lock_guard<std::mutex> g(rq_mu_);
        ready_.clear();
        crop_ready_.clear();
    }
    {
        std::lock_guard<std::mutex> g(crop_mu_);
        crop_done_.clear();
    }
    for (auto& m : ms) {
        std::lock_guard<std::mutex> lk(m->mu);
        m->cq.clear();
    }
    workers_.clear();
}

void Scheduler::release_models() {
    std::map<std::string, std::shared_ptr<ModelRt>> ms;
    {
        std::lock_guard<std::mutex> g(models_mu_);
        ms.swap(models_);
    }
    for (auto& [id, m] : ms) stop_model(m);
}

std::shared_ptr<ModelRt> Scheduler::model(const std::string& id) {
    std::lock_guard<std::mutex> g(models_mu_);
    auto it = models_.find(id);
    return it == models_.end() ? nullptr : it->second;
}

json Scheduler::models_msg() {
    json loaded = json::array(), failed = json::object();
    std::lock_guard<std::mutex> g(models_mu_);
    for (auto& [id, m] : models_) {
        if (m->loaded) loaded.push_back(id);
        else failed[id] = m->error;
    }
    return {{"t", "models"}, {"loaded", loaded}, {"failed", failed}};
}

json Scheduler::embed(const json& cmd) {
    const auto& rq = cmd.contains("req") ? cmd["req"] : json("");
    const std::string req = rq.is_string() ? rq.get<std::string>() : rq.dump();
    const std::string path = cmd.value("path", std::string());
    const std::string mid = cmd.contains("model") && cmd["model"].is_string() ? cmd["model"].get<std::string>() : "";
    json out = {{"t", "embed"}, {"req", req}, {"ok", false}};
    std::shared_ptr<ModelRt> m;
    if (!mid.empty()) {
        m = model(mid);
        if (!m) { out["error"] = "unknown model"; return out; }
        if (m->spec.type != "embedding") { out["error"] = "not an embedding model"; return out; }
        if (!m->loaded) { out["error"] = "model not loaded: " + m->error; return out; }
    } else {  // no model given: the first loaded embedding model
        std::lock_guard<std::mutex> g(models_mu_);
        for (auto& [id, x] : models_)
            if (x->loaded && x->spec.type == "embedding") { m = x; break; }
        if (!m) { out["error"] = "no embedding model"; return out; }
    }
    if (path.empty() || access(path.c_str(), R_OK) != 0) { out["error"] = "file not found: " + path; return out; }
    // image decode, face_det and embedding run on the crop thread, which answers
    json r = {{"req", req}, {"path", path}, {"model", m->spec.id}, {"aligned", cmd.value("aligned", false)}};
    {
        std::lock_guard<std::mutex> g(crop_mu_);
        embed_reqs_.push_back(std::move(r));
    }
    crop_cv_.notify_one();
    return nullptr;
}

void Scheduler::stop_model(const std::shared_ptr<ModelRt>& m) {
    m->stop = true;
    m->cv.notify_all();
    if (m->gather.joinable()) m->gather.join();
    if (m->cpu) m->cpu->shutdown();  // joins its worker; queued crops count as never run (a later retry may send)
}

// runtime cpu (cpu_model.hpp): one ONNX session + worker thread per model. Only vehicle_attr has a CPU decoder;
// the file is the model's batch-1 entry (one crop per run).
bool Scheduler::cpu_load(ModelRt& m) {
    const ModelSpec& s = m.spec;
    if (s.type != "vehicle_attr") { m.error = "type " + s.type + " has no cpu runtime"; return false; }
    if (s.files.empty()) { m.error = "no files"; return false; }
    const std::string& file = s.files.begin()->second;
    if (access(file.c_str(), R_OK) != 0) { m.error = "file not found: " + file; return false; }
    std::string err;
    auto cm = CpuModel::load(file, s, s.threads > 0 ? s.threads : o_.cpu_threads, o_.cpu_queue, err);
    if (!cm) { m.error = err; return false; }
    if (!vehicle_attr_check_outputs(cm->sizes(), err)) { m.error = file + ": " + err; return false; }
    const std::string id = s.id;
    cm->start([this, id](CropItem& it, const std::vector<std::vector<float>>& outs) {
                  vehicle_attr_emit(id, it, vehicle_attr_decode(outs));
              },
              [](CropItem& it) {
                  if (it.ares) it.ares->conf = 0.f;
              });
    m.cpu = std::move(cm);
    return true;
}

void Scheduler::upsert_model(const json& cmd) {
    ModelSpec spec;
    std::string err;
    if (!ModelSpec::parse(cmd, spec, err)) {
        logf("warn", "bad model command: %s", err.c_str());
        const std::string id = cmd.value("id", json("")).is_string() ? cmd.value("id", std::string()) : std::string();
        if (!id.empty() && !model(id)) {  // report it as failed so the runner sees why
            auto m = std::make_shared<ModelRt>();
            m->spec.id = id;
            m->error = err;
            std::lock_guard<std::mutex> g(models_mu_);
            models_[id] = m;
        }
        emit(models_msg());
        return;
    }
    auto old = model(spec.id);
    if (old && old->spec == spec && old->loaded) {
        emit(models_msg());  // unchanged (a failed model is retried on every re-declaration)
        return;
    }
    auto m = std::make_shared<ModelRt>();
    m->spec = spec;
    m->detector = spec.type == "yolo_det" && spec.stage != "crop";
    m->crop_npu = spec.runtime == "npu" &&
                  (spec.type == "face_det" || spec.type == "embedding" || spec.type == "plate_det" ||
                   spec.type == "plate_kpt" || spec.type == "plate_ocr" || spec.type == "vehicle_attr" ||
                   spec.type == "classify" || spec.type == "crop_det");
    if (!known_type(spec.type)) {
        m->error = "unknown type " + spec.type;
    } else if (spec.runtime == "cpu") {
        m->loaded = cpu_load(*m);
    } else if (m->detector) {
        m->loaded = yolo_load(*m);
    } else if (spec.type == "face_det") {
        m->loaded = face_det_load(*m);
    } else if (spec.type == "embedding") {
        m->loaded = embedding_load(*m);
    } else if (spec.type == "plate_det" || spec.type == "plate_ocr" || spec.type == "crop_det") {
        m->loaded = plate_det_load(*m);
    } else if (spec.type == "classify") {
        m->loaded = classify_load(*m);
    } else if (spec.type == "plate_kpt") {
        m->loaded = plate_kpt_load(*m);
    } else if (spec.type == "vehicle_attr") {
        m->loaded = vehicle_attr_load(*m);
    } else {
        m->loaded = stub_load(*m);
    }
    if (m->loaded && m->crop_npu && old) {  // queued crops / embed requests move to the new graphs
        std::scoped_lock lk(old->mu, m->mu);
        m->cq.swap(old->cq);
    }
    if (m->loaded && m->detector) {
        // staging / output buffers get their bytes on first use (lazybuf.hpp): a detector no camera runs costs nothing,
        // a busy one only the buffers it has in flight at once (was 3 x B8 staging + 32 x B8 outputs, ~105 MB each)
        // RK3588: one staging buffer per NPU thread + 2, so a busy detector keeps every context (2 per core) fed
        const int nb = std::max(3, o_.npu_threads + 2);
        m->staging.assign(size_t(nb), std::vector<uint8_t>());
        m->free_bufs.clear();
        for (int i = 0; i < nb; ++i) m->free_bufs.push_back(i);
        for (int i = 0; i < 32; ++i) m->outbufs.push_back(std::make_unique<OutBuf>());
        m->gather = std::thread([this, m] { gather_loop(m); });
    }
    logf(m->loaded ? "info" : "warn", "model %s (%s, %s) %s%s", spec.id.c_str(), spec.type.c_str(), spec.stage.c_str(),
         m->loaded ? (m->detector || m->crop_npu ? "loaded" : m->cpu ? "loaded (cpu)" : "loaded (placeholder: file check only)")
                   : "failed: ",
         m->loaded ? "" : m->error.c_str());
    {
        std::lock_guard<std::mutex> g(models_mu_);
        models_[spec.id] = m;
    }
    if (old) stop_model(old);
    // Jobs still waiting for this model id: the new detector takes them, otherwise complete them without it.
    if (!(m->loaded && m->detector) && cams_)
        for (auto& c : cams_->list())
            for (auto& j : c->take_all(spec.id)) skip(c, j, spec.id);
    emit(models_msg());
}

void Scheduler::unload_model(const std::string& id) {
    if (cams_)
        for (auto& c : cams_->list()) {
            auto cfg = c->config();
            if (cfg && std::find(cfg->models.begin(), cfg->models.end(), id) != cfg->models.end()) {
                logf("warn", "unload %s refused: camera %s still uses it", id.c_str(), c->id.c_str());
                emit(models_msg());
                return;
            }
        }
    std::shared_ptr<ModelRt> m;
    {
        std::lock_guard<std::mutex> g(models_mu_);
        auto it = models_.find(id);
        if (it != models_.end()) {
            m = it->second;
            models_.erase(it);
        }
    }
    if (m) {
        stop_model(m);
        {
            std::lock_guard<std::mutex> lk(m->mu);
            for (auto& c : m->cq)
                if (c->ares) c->ares->conf = 0.f;  // queued vehicle_attr crops never ran
            m->cq.clear();
        }
        if (cams_)
            for (auto& c : cams_->list())
                for (auto& j : c->take_all(id)) skip(c, j, id);
        logf("info", "model %s unloaded", id.c_str());
    }
    emit(models_msg());
}

void Scheduler::on_frame(const std::shared_ptr<Camera>& cam, const FramePtr& fr) {
    auto cfg = cam->config();
    std::vector<std::string> needs;
    std::vector<std::pair<int, int>> sizes;
    for (auto& id : cfg->models) {
        auto m = model(id);
        if (!m || !m->loaded || !m->detector) continue;
        // each detector at its own rate on the camera's stream (model_fps; lowfps: manifest fps; else every frame)
        if (!cam->gates[id].due(fr->t_mono, gate_fps(model_rate(*cfg, m->spec), cam->dec.fps))) continue;
        cam->count_run(id);
        needs.push_back(id);
        std::pair<int, int> sz{m->spec.in_w, m->spec.in_h};
        if (std::find(sizes.begin(), sizes.end(), sz) == sizes.end()) sizes.push_back(sz);
    }
    if (needs.empty()) return;
    for (auto& [w, h] : sizes) cam->letterbox(*fr, w, h);
    auto job = std::make_shared<Job>();
    job->fr = fr;
    job->cfg = cfg;
    job->needs = needs;
    job->taken.assign(needs.size(), 0);
    job->remaining = int(needs.size());
    cam->enqueue(job);
}

void Scheduler::sweep() {
    if (!cams_) return;
    const double now = mono_ms();
    for (auto& c : cams_->list()) {
        auto stale = c->take_stale(now, 3000);
        if (!stale.empty()) logf("debug", "cam %s: %zu stale job needs skipped", c->id.c_str(), stale.size());
        for (auto& [j, id] : stale) skip(c, j, id);
    }
}

void Scheduler::skip(const std::shared_ptr<Camera>& cam, const JobPtr& job, const std::string& model_id) {
    PostItem it;
    it.cam = cam;
    it.job = job;
    it.model_id = model_id;
    workers_[size_t(cam->worker) % workers_.size()]->push(std::move(it));
}

// The gather thread copies queued frames into a staging buffer (and waits up to --batch-wait-ms to fill the largest
// batch) while the NPU thread runs the previous batch, so copies and waits overlap with inference.
void Scheduler::gather_loop(std::shared_ptr<ModelRt> m) {
    const std::string id = m->spec.id;
    const int B = m->net->max_batch();
    const size_t fb = size_t(m->spec.in_w) * m->spec.in_h * 3;
    std::vector<std::shared_ptr<Camera>> cams;
    uint64_t seen_version = ~0ull;
    size_t rr = 0;
    while (!m->stop && !g_stop) {
        int buf;
        {
            std::unique_lock<std::mutex> lk(m->mu);
            m->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return m->stop || g_stop || !m->free_bufs.empty(); });
            if (m->stop || g_stop) break;
            if (m->free_bufs.empty()) continue;
            buf = m->free_bufs.back();
            m->free_bufs.pop_back();
        }
        if (cams_ && cams_->version() != seen_version) { seen_version = cams_->version(); cams = cams_->list(); }
        BatchJob job{m, buf, {}};
        if (!cams.empty()) {
            uint8_t* dst = nullptr;  // the staging slot gets its bytes with the first frame (lazybuf.hpp)
            const double t_first = mono_ms();
            for (;;) {
                // Drain each camera's queued frames in order; one frame per camera per batch would cap a camera
                // at one frame per NPU cycle (~22 fps with 16 cameras) and drop frames of 25 fps sources.
                for (size_t j = 0; j < cams.size() && (int)job.picks.size() < B; ++j) {
                    auto& c = cams[(rr + j) % cams.size()];
                    while ((int)job.picks.size() < B) {
                        JobPtr jp = c->take(id);
                        if (!jp) break;
                        const uint8_t* in = jp->fr->input(m->spec.in_w, m->spec.in_h);
                        if (!in) { skip(c, jp, id); continue; }  // letterboxed for another input size (reload)
                        if (!dst) {  // the slot is ours until the batch is queued
                            ensure_bytes(m->staging[size_t(buf)], size_t(B) * fb, &m->buf_bytes);
                            dst = m->staging[size_t(buf)].data();
                        }
                        std::memcpy(dst + job.picks.size() * fb, in, fb);
                        job.picks.push_back({c, std::move(jp)});
                    }
                }
                if ((int)job.picks.size() >= B || job.picks.empty() || o_.batch_wait_ms <= 0 || g_stop || m->stop) break;
                const double waited = mono_ms() - t_first;
                // past --batch-wait-ms: send now if the NPU could start it now; while it is busy, keep filling
                // (a fuller batch costs no extra latency then) — 16 cameras: 3.1 -> ~5 frames per call
                if (waited >= o_.batch_wait_ms &&
                    !((npu_running_ || ready_n_ > 0) && waited < std::max(o_.batch_wait_ms, o_.batch_wait_max_ms)))
                    break;
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
            rr = (rr + 1) % cams.size();
        }
        if (job.picks.empty()) {
            { std::lock_guard<std::mutex> lk(m->mu); m->free_bufs.push_back(buf); }
            std::this_thread::sleep_for(std::chrono::microseconds(1000));  // nothing queued yet
            continue;
        }
        { std::lock_guard<std::mutex> lk(rq_mu_); ready_.push_back(std::move(job)); ++ready_n_; }
        rq_cv_.notify_all();
    }
}

void Scheduler::hw_advance(double now) {
    if (acc_t_ <= 0) acc_t_ = now;
    const double f = std::exp(-(now - acc_t_) / 1000.0);
    det_acc_ *= f;
    crop_acc_ *= f;
    acc_t_ = now;
    // RK3588: several contexts per core (--npu-threads 6 = 2 per core). A core is busy while at least one of its
    // contexts executes (a second context waiting on the same core is not counted twice); busy = busy core-time /
    // cores, split between detector and crop batches by how many of each are executing.
    const int n = hw_det_ + hw_crop_;
    if (n > 0 && hw_t_ > 0) {
        const int nc = std::clamp(o_.npu_cores, 1, 8);
        int busy = 0;
        for (int k = 0; k < nc; ++k) busy += hw_core_[k] > 0;
        const double dt = now - hw_t_, share = dt * busy / double(nc);
        det_acc_ += share * hw_det_ / n;
        crop_acc_ += share * hw_crop_ / n;
        std::lock_guard<std::mutex> sl(st_mu_);
        npu_.busy_ms += share;
        crop_busy_ms_ += share * hw_crop_ / n;
    }
    hw_t_ = now;
}

void Scheduler::hw_begin(bool crop, int core) {
    std::lock_guard<std::mutex> lk(acc_mu_);
    hw_advance(mono_ms());
    ++(crop ? hw_crop_ : hw_det_);
    ++hw_core_[std::clamp(core, 0, 7)];
}

void Scheduler::hw_end(bool crop, int core) {
    std::lock_guard<std::mutex> lk(acc_mu_);
    hw_advance(mono_ms());
    --(crop ? hw_crop_ : hw_det_);
    --hw_core_[std::clamp(core, 0, 7)];
}

void Scheduler::npu_loop(int slot) {
    // NPU time of detector / crop batches, exponentially decayed over ~1 s (value / 1000 = share of the NPU).
    // Crop batches run only when no detector batch is ready (they never queue ahead of a frame), and only while
    // their share stays below max(--crop-npu-share, 0.9 - detector share): detectors waiting on a filling batch
    // (--batch-wait-ms) would otherwise lose the NPU to crop work whenever it is saturated.
    // Several of these threads run (--npu-threads): each uses its own job slot of a graph, so one thread copies its
    // outputs out (fetch) while another's batch executes; the slot mutex keeps one batch per RKNN context (slot k = NPU core k).
    auto crop_ok = [&] {
        std::lock_guard<std::mutex> lk(acc_mu_);
        hw_advance(mono_ms());
        return crop_acc_ / 1000.0 < std::max(o_.crop_npu_share, 0.9 - det_acc_ / 1000.0);
    };
    // RK3588 (pi5): with the NPU saturated by frame detectors a detector batch is always ready, so "crops only when no
    // detector batch waits" starved plates / attributes completely (8 x 2K vehicle + 4 person cameras: 116 of 24 000
    // plate crops ran). Below --crop-npu-share crops go first; frames then drop at the camera queue instead.
    auto crop_below_min = [&] {
        std::lock_guard<std::mutex> lk(acc_mu_);
        hw_advance(mono_ms());
        return crop_acc_ / 1000.0 < o_.crop_npu_share;
    };
    while (!g_stop) {
        BatchJob job;
        std::shared_ptr<CropBatch> cb;
        {
            std::unique_lock<std::mutex> lk(rq_mu_);
            for (;;) {
                if (g_stop) break;
                if (!crop_ready_.empty() && !ready_.empty() && crop_below_min()) {  // guaranteed crop share
                    cb = std::move(crop_ready_.front());
                    crop_ready_.pop_front();
                    ++npu_running_;
                    break;
                }
                if (!ready_.empty()) {  // detector batches first
                    job = std::move(ready_.front());
                    ready_.pop_front();
                    --ready_n_;
                    ++npu_running_;
                    break;
                }
                if (!crop_ready_.empty() && crop_ok()) {
                    cb = std::move(crop_ready_.front());
                    crop_ready_.pop_front();
                    ++npu_running_;
                    break;
                }
                rq_cv_.wait_for(lk, std::chrono::milliseconds(crop_ready_.empty() ? 50 : 2));
            }
            if (g_stop) break;
        }
        if (cb) {
            // one batch in flight per crop model (crop_dispatch); it runs on this thread's slot (= NPU core), so
            // different crop models and detectors spread over the cores; the slot lock guards the context
            NpuGraph& cg = *cb->g;
            const int cs = slot % std::max(1, cg.jobs);
            const double t0 = mono_ms();
            {
                std::lock_guard<std::mutex> sl(cg.slot_mu[cs]);
                hw_begin(true, cs % std::max(1, o_.npu_cores));
                const double r0 = mono_ms();
                cb->m->net->run(cg, cs, cb->in.data());
                const double run_ms = mono_ms() - r0;
                hw_end(true, cs % std::max(1, o_.npu_cores));
                if (!cb->items.empty()) {
                    std::lock_guard<std::mutex> stl(st_mu_);
                    for (auto& it : cb->items)
                        if (!it->cam.empty()) npu_.cam_ms[it->cam] += run_ms / double(cb->items.size());
                }
                --npu_running_;
                cb->m->net->fetch(cg, cs, cb->out.data());
            }
            cb->npu_ms = mono_ms() - t0;
            {
                std::lock_guard<std::mutex> lk(crop_mu_);
                crop_done_.push_back(std::move(cb));
            }
            crop_cv_.notify_one();
            continue;
        }
        ModelRt& m = *job.m;
        const int n = (int)job.picks.size();
        const size_t fb = size_t(m.spec.in_w) * m.spec.in_h * 3;
        NpuGraph& g = m.net->pick(n);
        uint8_t* input = m.staging[job.buf].data();
        const int run = std::min(n, g.batch);  // n <= max batch by construction
        if (run < g.batch) std::memset(input + size_t(run) * fb, 0, size_t(g.batch - run) * fb);
        OutBuf* ob = nullptr;
        while (!ob && !g_stop) {  // claim a free output buffer (refs 0 -> run) — other NPU threads claim too;
            // its bytes come on first use (lazybuf.hpp): only as many buffers as are ever in flight at once are resident
            ob = claim_lazy(m.outbufs, run, g.out_size, &m.buf_bytes);
            if (!ob) std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
        if (!ob) break;
        const int js = slot % std::max(1, g.jobs);
        const double t0 = mono_ms();
        {
            std::lock_guard<std::mutex> sl(g.slot_mu[js]);
            hw_begin(false, js % std::max(1, o_.npu_cores));
            const double r0 = mono_ms();
            m.net->run(g, js, input);
            const double run_ms = mono_ms() - r0;
            hw_end(false, js % std::max(1, o_.npu_cores));
            {
                std::lock_guard<std::mutex> stl(st_mu_);
                for (int i = 0; i < run; ++i) npu_.cam_ms[job.picks[size_t(i)].cam->id] += run_ms / double(run);
            }
            --npu_running_;
            {
                std::lock_guard<std::mutex> lk(m.mu);
                m.free_bufs.push_back(job.buf);  // staging copied into the NPU job by load_tensor
            }
            m.cv.notify_all();
            m.net->fetch(g, js, ob->data.data());
        }
        (void)t0;
        const int A = yolo_anchors(g, int(m.spec.classes.size()));
        for (int i = 0; i < run; ++i) {
            auto& pk = job.picks[i];
            PostItem it;
            it.cam = pk.cam;
            it.job = pk.job;
            it.model_id = m.spec.id;
            it.m = job.m;
            it.buf = ob;
            it.index = i;
            it.anchors = A;
            it.scale = g.scale;
            it.zp = g.zp;
            it.g = &g;
            workers_[size_t(pk.cam->worker) % workers_.size()]->push(std::move(it));
        }
        std::lock_guard<std::mutex> lk(st_mu_);
        ++npu_.calls;
        npu_.frames += run;
    }
}

Scheduler::NpuStats Scheduler::npu_stats() {
    std::lock_guard<std::mutex> lk(st_mu_);
    return npu_;
}

json Scheduler::mem_stats() {
    size_t post_q = 0;
    for (auto& w : workers_) post_q += w->queued();
    size_t ready, crop_ready, crop_done, embed_reqs, miss, cq = 0, cpu_q = 0, outbufs_busy = 0, buf_bytes = 0;
    {
        std::lock_guard<std::mutex> g(rq_mu_);
        ready = ready_.size();
        crop_ready = crop_ready_.size();
    }
    {
        std::lock_guard<std::mutex> g(crop_mu_);
        crop_done = crop_done_.size();
        embed_reqs = embed_reqs_.size();
    }
    {
        std::lock_guard<std::mutex> g(miss_mu_);
        miss = crop_miss_.size();
    }
    {
        std::lock_guard<std::mutex> g(models_mu_);
        for (auto& [id, m] : models_) {
            std::lock_guard<std::mutex> lk(m->mu);
            cq += m->cq.size();
            for (auto& b : m->outbufs) outbufs_busy += b->refs > 0;
            buf_bytes += m->buf_bytes;
            if (m->cpu) cpu_q += m->cpu->queued();
        }
    }
    return {{"post_q", post_q}, {"ready", ready}, {"crop_ready", crop_ready}, {"crop_done", crop_done},
            {"embed_reqs", embed_reqs}, {"crop_miss", miss}, {"crop_q", cq}, {"cpu_q", cpu_q},
            {"attr_held", attr_held_.load()}, {"outbufs_busy", outbufs_busy},
            {"detbuf_mb", std::round(double(buf_bytes) / (1024.0 * 1024.0) * 100) / 100}};
}

json Scheduler::hook_runs() {
    json r = json::object();
    std::lock_guard<std::mutex> g(models_mu_);
    for (auto& [id, m] : models_)
        if (m->loaded && !m->detector && !m->crop_npu && !m->cpu) r[id] = (unsigned long long)m->runs.load();
    return r;
}

std::vector<double> Scheduler::take_latencies() {
    std::vector<double> v;
    std::lock_guard<std::mutex> lk(st_mu_);
    v.swap(lat_ms_);
    return v;
}

void Scheduler::add_latencies(std::vector<double>& v) {
    std::lock_guard<std::mutex> lk(st_mu_);
    lat_ms_.insert(lat_ms_.end(), v.begin(), v.end());
    v.clear();
}

}  // namespace aibox
