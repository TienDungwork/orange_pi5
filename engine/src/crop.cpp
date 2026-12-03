// Crop-stage NPU pipeline of the Scheduler (see crop.hpp).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "cpu_model.hpp"
#include "image.hpp"
#include "models/plate.hpp"
#include "scheduler.hpp"
#include "snapshot.hpp"

namespace aibox {

static constexpr float kFaceNms = 0.4f;
static constexpr int kEmbedMaxSide = 1280;  // enrolment photos are downscaled to this before detection

bool Scheduler::cam_alive(const std::string& id) { return !cams_ || cams_->get(id) != nullptr; }

// Debug: AIBOX_DUMP_FACES=<dir> writes the first 500 aligned faces as <dir>/<cam>_<track>_<n>_q<q>.jpg
// (enrolment photos: embed_<req>.jpg). Crop thread only.
static void dump_face(const CropItem& it, int w, int h) {
    static const char* dir = std::getenv("AIBOX_DUMP_FACES");
    static int n = 0;
    if (!dir || !*dir || n >= 500) return;
    char name[256];
    if (it.req.empty())
        std::snprintf(name, sizeof name, "%s/%s_%d_%04d_q%02d.jpg", dir, it.cam.c_str(), it.track, n,
                      int(it.face.q * 100));
    else
        std::snprintf(name, sizeof name, "%s/embed_%04d.jpg", dir, n);
    ++n;
    std::string err;
    write_jpeg(name, it.aligned.data(), w, h, 95, err);
}

void Scheduler::crop_push(const std::shared_ptr<ModelRt>& m, std::shared_ptr<CropItem> it) {
    it->t_queued = mono_ms();
    if (it->prio >= 0) {  // plate crop: priority queue (plate_gate.hpp)
        it->prio = plate_prio(it->try_n, it->ptrack ? it->ptrack->reads.load() : 0);
        bool pushed = true;
        int dropped_prio = -1;
        {
            std::lock_guard<std::mutex> lk(m->mu);
            auto prio = [&](size_t i) { return m->cq[i]->prio; };
            if (int(m->cq.size()) >= std::max(1, o_.crop_queue)) {
                const size_t v = prio_victim(m->cq.size(), it->prio, prio);
                if (v == m->cq.size()) {
                    pushed = false;
                    dropped_prio = it->prio;
                } else {
                    dropped_prio = m->cq[v]->prio;
                    m->cq.erase(m->cq.begin() + long(v));
                }
            }
            if (pushed) m->cq.insert(m->cq.begin() + long(prio_insert_pos(m->cq.size(), it->prio, prio)), std::move(it));
            if (dropped_prio >= 0) {
                ++m->crop_dropped;
                ++crop_dropped_;
                if (dropped_prio == 0) ++m->crop_dropped_first;
            }
        }
        if (!pushed) return;
        {
            std::lock_guard<std::mutex> lk(crop_mu_);
            crop_kick_ = true;
        }
        crop_cv_.notify_one();
        return;
    }
    {
        std::lock_guard<std::mutex> lk(m->mu);
        if (int(m->cq.size()) >= std::max(1, o_.crop_queue)) {  // NPU behind: drop the oldest crop (never a request)
            auto victim = std::find_if(m->cq.begin(), m->cq.end(), [](const auto& c) { return c->req.empty(); });
            if (victim != m->cq.end()) {
                if ((*victim)->ares) (*victim)->ares->conf = 0.f;  // vehicle_attr: never ran (the gate may retry)
                m->cq.erase(victim);
                ++m->crop_dropped;
                ++crop_dropped_;
            }
        }
        m->cq.push_back(std::move(it));
    }
    {
        std::lock_guard<std::mutex> lk(crop_mu_);
        crop_kick_ = true;
    }
    crop_cv_.notify_one();
}

void Scheduler::crop_loop() {
    std::vector<std::shared_ptr<ModelRt>> ms;
    for (;;) {
        std::deque<std::shared_ptr<CropBatch>> done;
        std::deque<json> reqs;
        {
            std::unique_lock<std::mutex> lk(crop_mu_);
            crop_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] {
                return g_stop || crop_stop_ || crop_kick_ || !crop_done_.empty() || !embed_reqs_.empty();
            });
            if (g_stop || crop_stop_) return;
            crop_kick_ = false;
            done.swap(crop_done_);
            reqs.swap(embed_reqs_);
        }
        for (auto& b : done) crop_finish(*b);
        for (auto& r : reqs) embed_begin(r);
        ms.clear();
        {
            std::lock_guard<std::mutex> g(models_mu_);
            for (auto& [id, m] : models_) if (m->loaded && m->crop_npu) ms.push_back(m);
        }
        const double now = mono_ms();
        // RK3588: up to --crop-inflight batches per model at once (b1 graphs on the NPU threads / cores); one batch
        // at a time capped each crop model at ~50-65 crops/s (pack -> NPU -> finish round trip)
        for (auto& m : ms)
            for (int i = 0; i < std::max(1, o_.crop_inflight) && crop_dispatch(m, now); ++i) {}
    }
}

// Pack the next batch of a crop model and hand it to the NPU threads (up to --crop-inflight batches per model).
bool Scheduler::crop_dispatch(const std::shared_ptr<ModelRt>& m, double now) {
    auto b = std::make_shared<CropBatch>();
    b->m = m;
    {
        std::lock_guard<std::mutex> lk(m->mu);
        if (m->cq_inflight >= std::max(1, o_.crop_inflight) || m->cq.empty()) return false;
        const int n = int(m->cq.size()), B = m->net->max_batch();
        // wait for a full batch, unless the oldest crop waited long enough or the queue is full (it would drop).
        // Embeddings wait longer: faces arrive one by one and ArcFace b1 costs 15.8 ms vs 5.4 ms per face at b8,
        // while 0.1 s more before a name shows is not noticeable.
        const double wait_ms = m->spec.type == "embedding" ? o_.embed_batch_wait_ms : o_.crop_batch_wait_ms;
        double oldest = m->cq.front()->t_queued;  // plate queues are ordered by priority, not age
        for (auto& c : m->cq) oldest = std::min(oldest, c->t_queued);
        if (n < B && n < o_.crop_queue && now - oldest < wait_ms) return false;
        // graph with the best throughput for n items: measured ms per graph once every graph ran, else assume
        // t(b) ~ b^0.75 (batching gain); ties go to the larger graph
        bool measured = true;
        for (auto& [bs, g] : m->net->graphs()) measured = measured && m->crop_ms.count(bs);
        double best = -1;
        for (auto& [bs, g] : m->net->graphs()) {
            const double t = measured ? std::max(1e-3, m->crop_ms[bs]) : std::pow(double(bs), 0.75);
            const double rate = std::min(n, bs) / t;
            if (rate >= best) { best = rate; b->g = g.get(); }
        }
        const int k = std::min(n, b->g->batch);
        for (int i = 0; i < k; ++i) { b->items.push_back(std::move(m->cq.front())); m->cq.pop_front(); }
        ++m->cq_inflight;
    }
    const ModelSpec& s = m->spec;
    NpuGraph& g = *b->g;
    b->in.resize(g.in_size);
    b->out.resize(g.out_size);
    InputLut lut;
    const size_t frame_elems = size_t(s.in_w) * s.in_h * 3;
    const int k = int(b->items.size());
    if (s.type == "face_det") {
        make_lut(g, 1.f / 255.f, 0.f, lut);
        for (int i = 0; i < k; ++i) {
            CropItem& it = *b->items[size_t(i)];
            it.lb = pack_face_input(lut, it.img.data(), it.iw, it.ih, s.in_w, s.in_h, b->in.data(), i);
        }
    } else if (s.type == "plate_det" || s.type == "plate_kpt" || s.type == "plate_ocr" || s.type == "vehicle_attr" ||
               s.type == "classify" || s.type == "crop_det") {
        // plates / crop_det (helmet): letterbox, pad 114 (ultralytics); vehicle_attr / classify: stretched to the
        // input (as the pi5 ALPR and server_aioc's B0 classifiers)
        make_lut(g, 1.f / s.std, -s.mean / s.std, lut);
        std::vector<uint8_t> canvas;
        for (int i = 0; i < k; ++i) {
            CropItem& it = *b->items[size_t(i)];
            canvas.assign(frame_elems, 114);
            if (s.type == "vehicle_attr" || s.type == "classify") {
                resize_rgb(it.img.data(), it.iw, it.ih, canvas.data(), s.in_w * 3, s.in_w, s.in_h);
                it.lb = Letterbox{};
            } else {
                it.lb = make_letterbox(it.iw, it.ih, s.in_w, s.in_h);
                resize_rgb(it.img.data(), it.iw, it.ih, canvas.data() + (size_t(it.lb.py) * s.in_w + it.lb.px) * 3,
                           s.in_w * 3, it.lb.cw, it.lb.ch);
            }
            pack_embedding_input(lut, canvas.data(), s.in_w, s.in_h, false, b->in.data(), i);  // NHWC, through the LUT
        }
    } else {
        make_lut(g, 1.f / s.std, -s.mean / s.std, lut);
        for (int i = 0; i < k; ++i)
            pack_embedding_input(lut, b->items[size_t(i)]->aligned.data(), s.in_w, s.in_h, s.layout != "NHWC",
                                 b->in.data(), i);
    }
    if (k < g.batch) pack_blank(lut, frame_elems, k, g.batch, b->in.data());
    {
        std::lock_guard<std::mutex> lk(rq_mu_);
        crop_ready_.push_back(std::move(b));
    }
    rq_cv_.notify_all();
    return true;
}

void Scheduler::crop_finish(CropBatch& b) {
    ModelRt& m = *b.m;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.cq_inflight > 0) --m.cq_inflight;
    }
    auto it = m.crop_ms.find(b.g->batch);
    if (it == m.crop_ms.end()) m.crop_ms[b.g->batch] = b.npu_ms;
    else it->second = 0.8 * it->second + 0.2 * b.npu_ms;
    ++m.crop_calls;
    m.crop_items += b.items.size();
    for (int i = 0; i < int(b.items.size()); ++i) {
        if (m.spec.type == "face_det") crop_face(m, b, i);
        else if (m.spec.type == "plate_det") crop_plate_det(m, b, i);
        else if (m.spec.type == "plate_kpt") crop_plate_kpt(m, b, i);
        else if (m.spec.type == "plate_ocr") crop_plate_ocr(m, b, i);
        else if (m.spec.type == "vehicle_attr") crop_vehicle_attr(m, b, i);
        else if (m.spec.type == "classify") crop_classify(m, b, i);
        else if (m.spec.type == "crop_det") crop_helmet(m, b, i);
        else crop_embedding(m, b, i);
    }
}

static std::string b64(const std::string& in) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const unsigned v = (unsigned(uint8_t(in[i])) << 16) | (unsigned(uint8_t(in[i + 1])) << 8) | uint8_t(in[i + 2]);
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63]; out += T[(v >> 6) & 63]; out += T[v & 63];
    }
    if (i < in.size()) {
        unsigned v = unsigned(uint8_t(in[i])) << 16;
        if (i + 1 < in.size()) v |= unsigned(uint8_t(in[i + 1])) << 8;
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63];
        out += i + 1 < in.size() ? T[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

// head crop (RGB iw x ih) -> JPEG, at most kHeadJpegSide px (nearest-neighbour subsample; event images are <= 480)
static constexpr int kHeadJpegSide = 480, kHeadJpegQuality = 85;
static bool head_jpeg(const std::vector<uint8_t>& rgb, int iw, int ih, std::string& out) {
    if (iw <= 0 || ih <= 0 || rgb.size() < size_t(iw) * ih * 3) return false;
    const int side = std::max(iw, ih);
    if (side <= kHeadJpegSide) return encode_jpeg(rgb.data(), iw, ih, kHeadJpegQuality, out);
    const int w = std::max(1, iw * kHeadJpegSide / side), h = std::max(1, ih * kHeadJpegSide / side);
    std::vector<uint8_t> small(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const int sy = std::min(ih - 1, y * ih / h);
        for (int x = 0; x < w; ++x) {
            const int sx = std::min(iw - 1, x * iw / w);
            std::memcpy(&small[(size_t(y) * w + x) * 3], &rgb[(size_t(sy) * iw + sx) * 3], 3);
        }
    }
    return encode_jpeg(small.data(), w, h, kHeadJpegQuality, out);
}

static json norm_box(const Face& f, int w, int h) {
    const float x1 = std::clamp(f.x1, 0.f, float(w)), x2 = std::clamp(f.x2, 0.f, float(w));
    const float y1 = std::clamp(f.y1, 0.f, float(h)), y2 = std::clamp(f.y2, 0.f, float(h));
    return {{"x", r4(x1 / w)}, {"y", r4(y1 / h)}, {"w", r4((x2 - x1) / w)}, {"h", r4((y2 - y1) / h)}};
}

static json attr_msg(const CropItem& it, const std::string& kind, const std::string& model) {
    return {{"t", "attr"}, {"cam", it.cam}, {"track", it.track}, {"cls", it.cls}, {"kind", kind}, {"ts", it.ts},
            {"model", model}, {"conf", r4(it.face.score)}, {"q", r4(it.face.q)},
            {"box", norm_box(it.face, it.fw, it.fh)}};
}

void Scheduler::crop_face(ModelRt& m, CropBatch& b, int i) {
    auto item = b.items[size_t(i)];
    CropItem& it = *item;
    std::vector<Face> faces;
    face_decode(*b.g, b.out.data(), i, m.spec.in_w, m.spec.in_h, o_.face_conf, kFaceNms, it.lb, it.ox, it.oy, faces);
    faces.erase(std::remove_if(faces.begin(), faces.end(),
                               [&](const Face& f) { return f.x2 - f.x1 < float(o_.face_min_px); }),
                faces.end());
    const Face* best = nullptr;
    float best_v = -1;
    for (auto& f : faces) {
        float v;
        if (!it.req.empty()) {
            v = (f.x2 - f.x1) * (f.y2 - f.y1);  // enrolment photo: the largest face
        } else {  // track crop: the most confident face, preferring one centred on the person box
            const float off = std::fabs((f.x1 + f.x2) / 2 - it.pcx) / std::max(1.f, 0.5f * it.pw);
            v = f.score * (1.f - 0.5f * std::min(1.f, off));
        }
        if (v > best_v) { best_v = v; best = &f; }
    }
    if (it.req.empty()) crop_result(it.cam + "/" + it.cls + "/" + std::to_string(it.track), best != nullptr, mono_ms());
    if (!best) {
        if (!it.req.empty()) embed_reply(it, false, "no_face", nullptr);
        return;
    }
    ++m.crop_out;
    it.face = *best;
    it.face.q = face_quality(it.face);
    it.det_id = m.spec.id;

    std::vector<std::shared_ptr<ModelRt>> next;
    if (!it.req.empty()) {
        auto e = model(it.emb_id);
        if (!e || !e->loaded || !e->crop_npu) { embed_reply(it, false, "model not loaded: " + it.emb_id, nullptr); return; }
        next.push_back(e);
    } else {
        if (!cam_alive(it.cam)) return;
        for (auto& mid : it.cfg->models) {
            auto e = model(mid);
            if (e && e->loaded && e->crop_npu && e->spec.type == "embedding" && e->spec.after == m.spec.id)
                next.push_back(e);
        }
    }
    if (next.empty()) {  // detector only: face box + quality
        emit(attr_msg(it, "face_det", m.spec.id));
        return;
    }
    std::vector<uint8_t> img = std::move(it.img);
    it.img.clear();
    for (size_t k = 0; k < next.size(); ++k) {
        auto& e = next[k];
        auto c = std::make_shared<CropItem>(it);
        c->aligned.resize(size_t(e->spec.in_w) * e->spec.in_h * 3);
        face_align(img.data(), it.iw, it.ih, it.ox, it.oy, it.face.kps, e->spec.in_w, c->aligned.data());
        dump_face(*c, e->spec.in_w, e->spec.in_h);
        // the head crop goes on with the embedding: its JPEG is the face_emb "jpg" (the core's event image)
        if (!it.req.empty()) c->img.clear();  // enrolment photo: only the vector is answered
        else if (k + 1 == next.size()) c->img = std::move(img);
        else c->img = img;
        crop_push(e, std::move(c));
    }
}

void Scheduler::crop_embedding(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    std::vector<float> v;
    embedding_vec(*b.g, b.out.data(), i, m.net->num_classes, v);
    ++m.crop_out;
    if (!it.req.empty()) { embed_reply(it, true, "", &v); return; }
    if (!cam_alive(it.cam)) return;
    json a = attr_msg(it, "face_emb", m.spec.id);
    a["det_model"] = it.det_id;
    if (!it.img.empty()) {  // the head crop this embedding came from (core: event image of the face that decided)
        std::string jpg;
        if (head_jpeg(it.img, it.iw, it.ih, jpg)) a["jpg"] = b64(jpg);
        it.img.clear();
        it.img.shrink_to_fit();
    }
    json vec = json::array();
    for (float f : v) vec.push_back(r4(f));
    a["vec"] = std::move(vec);
    emit(a);
}

void Scheduler::embed_reply(const CropItem& it, bool ok, const std::string& err, const std::vector<float>* vec) {
    json out = {{"t", "embed"}, {"req", it.req}, {"ok", ok}};
    if (!ok) {
        out["error"] = err;
    } else {
        json v = json::array();
        for (float f : *vec) v.push_back(r4(f));
        out["vec"] = std::move(v);
        out["model"] = it.emb_id;
        out["conf"] = r4(it.face.score);
        out["q"] = r4(it.face.q);
        out["box"] = norm_box(it.face, it.fw, it.fh);
    }
    emit(out);
}

// {"cmd":"embed"} after validation (Scheduler::embed): decode the image, queue it to the face detector.
void Scheduler::embed_begin(const json& cmd) {
    auto it = std::make_shared<CropItem>();
    it->req = cmd.value("req", std::string());
    it->emb_id = cmd.value("model", std::string());
    auto e = model(it->emb_id);
    if (!e || !e->loaded) { embed_reply(*it, false, "model not loaded: " + it->emb_id, nullptr); return; }
    if (cmd.value("aligned", false)) {  // already aligned to the 5-point template (e.g. 112x112 benchmark faces): no detector
        std::vector<uint8_t> img;
        int w = 0, h = 0;
        std::string err;
        if (!load_image_rgb(cmd.value("path", std::string()), kEmbedMaxSide, img, w, h, err)) {
            embed_reply(*it, false, err, nullptr);
            return;
        }
        const int ew = e->spec.in_w, eh = e->spec.in_h;
        it->aligned.resize(size_t(ew) * eh * 3);
        if (w == ew && h == eh) std::memcpy(it->aligned.data(), img.data(), it->aligned.size());
        else resize_rgb(img.data(), w, h, it->aligned.data(), ew * 3, ew, eh);
        it->face.q = 1.f;
        ++crop_queued_;
        crop_push(e, std::move(it));
        return;
    }
    std::shared_ptr<ModelRt> det;
    {
        std::lock_guard<std::mutex> g(models_mu_);
        auto a = models_.find(e->spec.after);
        if (a != models_.end() && a->second->loaded && a->second->crop_npu && a->second->spec.type == "face_det")
            det = a->second;
        for (auto& [id, x] : models_)
            if (!det && x->loaded && x->crop_npu && x->spec.type == "face_det") det = x;
    }
    if (!det) { embed_reply(*it, false, "no face detector", nullptr); return; }
    std::string err;
    if (!load_image_rgb(cmd.value("path", std::string()), kEmbedMaxSide, it->img, it->iw, it->ih, err)) {
        embed_reply(*it, false, err, nullptr);
        return;
    }
    it->fw = it->iw;
    it->fh = it->ih;
    it->pcx = it->iw / 2.f;
    it->pw = float(it->iw);
    ++crop_queued_;
    crop_push(det, std::move(it));
}

json Scheduler::crop_stats() {
    json models = json::object();
    {
        std::lock_guard<std::mutex> g(models_mu_);
        for (auto& [id, m] : models_) {
            if (m->loaded && m->cpu) {  // runtime cpu: one crop per run; avg_ms = pre-processing + Session::Run
                const uint64_t runs = m->cpu->runs.load();
                models[id] = {{"calls", (unsigned long long)runs},
                              {"items", (unsigned long long)runs},
                              {"out", (unsigned long long)m->cpu->out.load()},
                              {"dropped", (unsigned long long)m->cpu->dropped.load()},
                              {"queue", m->cpu->queued()},
                              {"avg_ms", runs ? r2(double(m->cpu->run_us.load()) / 1000.0 / double(runs)) : 0.0},
                              {"errors", (unsigned long long)m->cpu->errors.load()},
                              {"runtime", "cpu"}};
                continue;
            }
            if (!m->loaded || !m->crop_npu) continue;
            size_t q;
            {
                std::lock_guard<std::mutex> lk(m->mu);
                q = m->cq.size();
            }
            models[id] = {{"calls", (unsigned long long)m->crop_calls.load()},
                          {"items", (unsigned long long)m->crop_items.load()},
                          {"out", (unsigned long long)m->crop_out.load()},
                          {"dropped", (unsigned long long)m->crop_dropped.load()},
                          {"queue", q}};
            if (m->spec.type == "plate_det" || m->spec.type == "plate_kpt" || m->spec.type == "plate_ocr")
                models[id]["dropped_first"] = (unsigned long long)m->crop_dropped_first.load();
        }
    }
    double busy;
    {
        std::lock_guard<std::mutex> lk(st_mu_);
        busy = crop_busy_ms_;
    }
    return {{"queued", (unsigned long long)crop_queued_.load()}, {"dropped", (unsigned long long)crop_dropped_.load()},
            {"busy_ms", busy}, {"models", models}};
}

}  // namespace aibox

namespace aibox {

int Scheduler::crop_misses(const std::string& key, double now) {
    std::lock_guard<std::mutex> g(miss_mu_);
    auto it = crop_miss_.find(key);
    if (it == crop_miss_.end()) return 0;
    if (now - it->second.second > 30000) { crop_miss_.erase(it); return 0; }  // stale (track gone)
    return it->second.first;
}

void Scheduler::crop_result(const std::string& key, bool face, double now) {
    std::lock_guard<std::mutex> g(miss_mu_);
    if (face) { crop_miss_.erase(key); return; }
    auto& e = crop_miss_[key];
    e.first = std::min(e.first + 1, 16);
    e.second = now;
    if (now - miss_prune_t_ > 60000) {  // tracks that ended: drop entries not updated for 30 s (track ids never repeat)
        miss_prune_t_ = now;
        for (auto i = crop_miss_.begin(); i != crop_miss_.end();) i = now - i->second.second > 30000 ? crop_miss_.erase(i) : std::next(i);
    }
}


// ------------------------------------------------------------------ license plates (plate.hpp)
static json box_json(const float b[4], int w, int h) {
    const float x1 = std::clamp(b[0], 0.f, float(w)), x2 = std::clamp(b[2], 0.f, float(w));
    const float y1 = std::clamp(b[1], 0.f, float(h)), y2 = std::clamp(b[3], 0.f, float(h));
    return {{"x", r4(x1 / w)}, {"y", r4(y1 / h)}, {"w", r4((x2 - x1) / w)}, {"h", r4((y2 - y1) / h)}};
}

// the plate's 4 corners normalised to the frame: [[x, y] TL, TR, BR, BL]
static json quad_json(const float q[8], int w, int h) {
    json r = json::array();
    for (int k = 0; k < 4; ++k) r.push_back({r4(q[2 * k] / w), r4(q[2 * k + 1] / h)});
    return r;
}

// plate_det on a vehicle crop: the highest-scoring plate (plate_recognize.py: argmax), cut exactly (no padding;
// int truncation, clamped), skipped below 16 x 8 px -> every plate_ocr model chained after this one.
void Scheduler::crop_plate_det(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    if (!cam_alive(it.cam)) return;
    std::vector<Det> dets;
    plate_graph_decode(*b.g, b.out.data(), i, m.spec.in_w, m.spec.in_h, 1, o_.plate_conf, o_.plate_nms, dets);
    if (dets.empty()) return;
    const Det& p = dets.front();  // score-descending
    const Letterbox& lb = it.lb;
    const int x1 = std::max(0, int((p.x1 - lb.px) / lb.s)), y1 = std::max(0, int((p.y1 - lb.py) / lb.s));
    const int x2 = std::min(it.iw, int((p.x2 - lb.px) / lb.s)), y2 = std::min(it.ih, int((p.y2 - lb.py) / lb.s));
    ++m.crop_out;
    it.plate_conf = p.score;
    it.plate_box[0] = it.ox + x1; it.plate_box[1] = it.oy + y1; it.plate_box[2] = it.ox + x2; it.plate_box[3] = it.oy + y2;
    if (x2 - x1 < 16 || y2 - y1 < 8) return;
    plate_forward(m, it, x1, y1, x2, y2, {}, 0, 0);
}

// plate_kpt on a vehicle crop (the pi5 ALPR's PlateReader::locate_kpt, plate_kpt_locate): conf, ROI and border
// checks, box = the corners' bounding box, skipped below 16 x 8 px; the quad warped straight when all 4 corners are
// visible (else the box is cut as plate_det does) -> the same plate_ocr chain as plate_det.
void Scheduler::crop_plate_kpt(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    if (!cam_alive(it.cam)) return;
    KptLocated p;
    if (!plate_kpt_locate(*b.g, b.out.data(), i, m.spec.in_w, m.spec.in_h, it.lb, it.iw, it.ih, o_.plate_kpt_conf,
                          o_.plate_kpt_vis, o_.plate_kpt_roi, p))
        return;
    ++m.crop_out;
    it.plate_conf = p.conf;
    it.plate_box[0] = it.ox + p.x1; it.plate_box[1] = it.oy + p.y1; it.plate_box[2] = it.ox + p.x2; it.plate_box[3] = it.oy + p.y2;
    if (p.x2 - p.x1 < 16 || p.y2 - p.y1 < 8) return;
    std::vector<uint8_t> warped;
    if (p.warp && warp_quad_rgb(it.img.data(), it.iw, it.ih, p.q, p.w, p.h, warped)) {
        it.has_quad = true;
        for (int j = 0; j < 4; ++j) { it.quad[2 * j] = it.ox + p.q[2 * j]; it.quad[2 * j + 1] = it.oy + p.q[2 * j + 1]; }
    } else {
        warped.clear();
    }
    plate_forward(m, it, p.x1, p.y1, p.x2, p.y2, std::move(warped), p.w, p.h);
}

void Scheduler::plate_forward(ModelRt& m, CropItem& it, int x1, int y1, int x2, int y2, std::vector<uint8_t> ocr_img,
                              int ow, int oh) {
    std::vector<std::shared_ptr<ModelRt>> next;
    for (auto& mid : it.cfg->models) {
        auto e = model(mid);
        if (e && e->loaded && e->crop_npu && e->spec.type == "plate_ocr" && e->spec.after == m.spec.id) next.push_back(e);
    }
    if (next.empty()) {  // detector only: the plate box
        json a = {{"t", "attr"}, {"cam", it.cam}, {"track", it.track}, {"cls", it.cls}, {"kind", "plate_det"},
                  {"ts", it.ts}, {"model", m.spec.id}, {"conf", r4(it.plate_conf)},
                  {"box", box_json(it.plate_box, it.fw, it.fh)}};
        if (it.has_quad) a["quad"] = quad_json(it.quad, it.fw, it.fh);
        emit(a);
        return;
    }
    // event image of the read: the plate with a margin (15 % of its width left/right, 30 % of its height above /
    // below), cut from the same vehicle crop the OCR input comes from
    std::vector<uint8_t> pj;
    int pjx0 = 0, pjy0 = 0, pjw = 0, pjh = 0;
    if (o_.plate_jpg && ocr_img.empty()) {  // warped plates: the warped plate itself (crop_plate_ocr)
        const int mx = int(0.15f * (x2 - x1)), my = int(0.3f * (y2 - y1));
        pjx0 = std::max(0, x1 - mx); pjy0 = std::max(0, y1 - my);
        pjw = std::min(it.iw, x2 + mx) - pjx0; pjh = std::min(it.ih, y2 + my) - pjy0;
        copy_region_rgb(it.img.data(), it.iw, pjx0, pjy0, pjw, pjh, pj);
    }
    for (size_t k = 0; k < next.size(); ++k) {
        auto& e = next[k];
        const bool last = k + 1 == next.size();
        auto c = std::make_shared<CropItem>();
        c->cam = it.cam; c->cls = it.cls; c->track = it.track; c->ts = it.ts; c->cfg = it.cfg;
        c->fw = it.fw; c->fh = it.fh;
        c->plate_conf = it.plate_conf;
        std::copy(it.plate_box, it.plate_box + 4, c->plate_box);
        c->has_quad = it.has_quad;
        std::copy(it.quad, it.quad + 8, c->quad);
        c->prio = it.prio; c->ptrack = it.ptrack; c->try_n = it.try_n;
        std::copy(it.vbox, it.vbox + 4, c->vbox);
        if (last) c->pjpg = std::move(pj);
        else c->pjpg = pj;
        c->pjw = pjw; c->pjh = pjh;
        if (!ocr_img.empty()) {  // plate_kpt: the plate warped straight
            if (last) c->img = std::move(ocr_img);
            else c->img = ocr_img;
            c->iw = ow;
            c->ih = oh;
        } else {
            copy_region_rgb(it.img.data(), it.iw, x1, y1, x2 - x1, y2 - y1, c->img);
            c->iw = x2 - x1;
            c->ih = y2 - y1;
        }
        c->ox = it.ox + x1;
        c->oy = it.oy + y1;
        c->det_id = m.spec.id;
        crop_push(e, std::move(c));
    }
}

// plate_ocr: one box per character -> plate_assemble -> attr kind "plate". conf = plate score x mean char score.
void Scheduler::crop_plate_ocr(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    if (!cam_alive(it.cam)) return;
    std::vector<Det> dets;
    plate_graph_decode(*b.g, b.out.data(), i, m.spec.in_w, m.spec.in_h, 36, o_.plate_char_conf, o_.plate_nms, dets);
    const Letterbox& lb = it.lb;
    for (Det& d : dets) {  // back to plate-crop pixels
        d.x1 = (d.x1 - lb.px) / lb.s; d.x2 = (d.x2 - lb.px) / lb.s;
        d.y1 = (d.y1 - lb.py) / lb.s; d.y2 = (d.y2 - lb.py) / lb.s;
    }
    const PlateText t = plate_assemble(dets);
    if (t.text.empty()) return;
    ++m.crop_out;
    json chars = json::array();
    for (const PlateChar& pc : t.chars) chars.push_back({{"c", std::string(1, pc.c)}, {"conf", r4(pc.conf)}});
    json a = {{"t", "attr"}, {"cam", it.cam}, {"track", it.track}, {"cls", it.cls}, {"kind", "plate"}, {"ts", it.ts},
              {"model", m.spec.id}, {"det_model", it.det_id}, {"text", t.text}, {"conf", r4(it.plate_conf * t.char_conf)},
              {"plate_conf", r4(it.plate_conf)}, {"char_conf", r4(t.char_conf)}, {"good", t.good}, {"two_line", t.two_line},
              {"area", int((it.plate_box[2] - it.plate_box[0]) * (it.plate_box[3] - it.plate_box[1]))},
              {"box", box_json(it.plate_box, it.fw, it.fh)}};
    if (it.ptrack) {  // the track's crop count (1 = its first crop) and texts so far, this one included
        a["try"] = it.try_n + 1;
        a["reads"] = it.ptrack->reads.fetch_add(1) + 1;
    }
    if (it.vbox[2] > it.vbox[0]) a["vbox"] = box_json(it.vbox, it.fw, it.fh);  // the vehicle's detection box
    if (it.has_quad) a["quad"] = quad_json(it.quad, it.fw, it.fh);  // plate_kpt: the corners the plate was warped from
    a["chars"] = std::move(chars);
    // server_aioc plate_color on the plate as read (warped straight, or cut out)
    if (!it.img.empty()) {
        const char* pc = plate_color(it.img.data(), it.iw, it.ih, it.iw * 3);
        if (*pc) a["plate_color"] = pc;
    }
    if (o_.plate_jpg && it.has_quad && !it.img.empty()) {
        // server_aioc plate_snapshot_warp: the warped plate, upscaled so w >= 128 or h >= 40, at most 400 x 200
        double w = it.iw, h = it.ih;
        if (w < 128 && h < 40) {
            const double k = std::max(128.0 / w, 40.0 / h);
            w *= k;
            h *= k;
        }
        const double c = std::min({1.0, 400.0 / w, 200.0 / h});
        const int jw = std::max(1, int(std::lround(w * c))), jh = std::max(1, int(std::lround(h * c)));
        std::vector<uint8_t> j(size_t(jw) * size_t(jh) * 3);
        resize_rgb(it.img.data(), it.iw, it.ih, j.data(), jw * 3, jw, jh);
        std::string jpg;
        if (encode_jpeg(j.data(), jw, jh, kHeadJpegQuality, jpg)) a["jpg"] = b64(jpg);
    } else if (!it.pjpg.empty()) {  // the plate (with a margin) exactly as read: the core's event plate image
        std::string jpg;
        if (encode_jpeg(it.pjpg.data(), it.pjw, it.pjh, kHeadJpegQuality, jpg)) a["jpg"] = b64(jpg);
    }
    emit(a);
}

void Scheduler::crop_vehicle_attr(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    json a = vehicle_attr_decode(*b.g, b.out.data(), i);
    if (!a.empty()) ++m.crop_out;
    vehicle_attr_emit(m.spec.id, it, std::move(a));
}

// ------------------------------------------------------------------ helmet samples (helmet_gate.hpp)
// server_aioc bike filter (bad_good_bike_b0): only a "good" bike (alone, not merged with another vehicle) with
// conf >= bike_min_conf goes on to the helmet detector chained after it; any other sample is reported without heads.
void Scheduler::crop_classify(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    float p = 0;
    const int c = classify_decode(*b.g, b.out.data(), i, int(m.spec.classes.size()), p);
    if (c >= 0) ++m.crop_out;
    if (!cam_alive(it.cam)) return;
    it.bike = c >= 0 ? m.spec.classes[size_t(c)] : "?";
    it.bike_conf = p;
    std::vector<std::shared_ptr<ModelRt>> next;
    for (auto& mid : it.cfg->models) {
        auto e = model(mid);
        if (e && e->loaded && e->crop_npu && e->spec.type == "crop_det" && e->spec.after == m.spec.id) next.push_back(e);
    }
    if (next.empty() || it.bike != "good" || p < o_.bike_min_conf || it.img2.empty()) {
        helmet_emit(m.spec.id, it, json::array());
        return;
    }
    for (size_t k = 0; k < next.size(); ++k) {
        auto c2 = std::make_shared<CropItem>();
        c2->cam = it.cam; c2->cls = it.cls; c2->track = it.track; c2->ts = it.ts; c2->cfg = it.cfg;
        c2->fw = it.fw; c2->fh = it.fh; c2->try_n = it.try_n;
        std::copy(it.vbox, it.vbox + 4, c2->vbox);
        c2->others = it.others;
        c2->bike = it.bike; c2->bike_conf = it.bike_conf;
        if (k + 1 == next.size()) c2->img = std::move(it.img2);
        else c2->img = it.img2;
        c2->iw = it.iw2; c2->ih = it.ih2; c2->ox = it.ox2; c2->oy = it.oy2;
        crop_push(next[k], std::move(c2));
    }
}

// helmet detector on the top half of the bike box: heads (conf >= helmet_conf, NMS helmet_nms) in frame coordinates
void Scheduler::crop_helmet(ModelRt& m, CropBatch& b, int i) {
    CropItem& it = *b.items[size_t(i)];
    if (!cam_alive(it.cam)) return;
    std::vector<Det> dets;
    crop_det_decode(*b.g, b.out.data(), i, m.spec.in_w, m.spec.in_h, int(m.spec.classes.size()), o_.helmet_conf,
                    o_.helmet_nms, dets);
    ++m.crop_out;
    const Letterbox& lb = it.lb;
    const float fw = float(it.fw), fh = float(it.fh);
    json heads = json::array();
    for (const Det& d : dets) {
        const float x1 = std::clamp(it.ox + (d.x1 - float(lb.px)) / lb.s, 0.f, fw);
        const float y1 = std::clamp(it.oy + (d.y1 - float(lb.py)) / lb.s, 0.f, fh);
        const float x2 = std::clamp(it.ox + (d.x2 - float(lb.px)) / lb.s, 0.f, fw);
        const float y2 = std::clamp(it.oy + (d.y2 - float(lb.py)) / lb.s, 0.f, fh);
        const std::string cls =
            d.cls >= 0 && size_t(d.cls) < m.spec.classes.size() ? m.spec.classes[size_t(d.cls)] : std::string("?");
        heads.push_back({{"cls", cls}, {"conf", r4(d.score)},
                         {"box", {r4(x1 / fw), r4(y1 / fh), r4(x2 / fw), r4(y2 / fh)}}});
    }
    helmet_emit(m.spec.id, it, std::move(heads));
}

void Scheduler::helmet_emit(const std::string& model_id, CropItem& it, json heads) {
    if (!cam_alive(it.cam)) return;
    const float fw = float(it.fw), fh = float(it.fh);
    json a = {{"t", "attr"}, {"cam", it.cam}, {"track", it.track}, {"cls", it.cls}, {"kind", "helmet"}, {"ts", it.ts},
              {"model", model_id}, {"n", it.try_n},
              {"vbox", {r4(it.vbox[0] / fw), r4(it.vbox[1] / fh), r4(it.vbox[2] / fw), r4(it.vbox[3] / fh)}},
              {"heads", std::move(heads)}, {"others", it.others.is_array() ? it.others : json::array()}};
    if (it.bike.empty()) {
        a["bike"] = nullptr;
    } else {
        a["bike"] = it.bike;
        a["bike_conf"] = r4(it.bike_conf);
    }
    emit(a);
}

// conf = the weakest of the three heads; it goes back to the track's gate (attr_gate.hpp: one retry when weak)
void Scheduler::vehicle_attr_emit(const std::string& model_id, CropItem& it, json a) {
    if (a.empty()) {
        if (it.ares) it.ares->conf = 0.f;
        return;
    }
    float conf = 1.f;
    for (const char* k : {"brand_conf", "color_conf", "seat_conf"})
        if (a.contains(k)) conf = std::min(conf, a[k].get<float>());
    if (it.ares) it.ares->conf = conf;
    if (!cam_alive(it.cam)) return;
    a["t"] = "attr"; a["cam"] = it.cam; a["track"] = it.track; a["cls"] = it.cls; a["kind"] = "vehicle_attr";
    a["ts"] = it.ts; a["model"] = model_id; a["conf"] = r4(conf);
    emit(a);
}

}  // namespace aibox
