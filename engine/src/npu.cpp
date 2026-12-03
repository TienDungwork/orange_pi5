#include "npu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "common.hpp"

namespace aibox {

// Serialises graph load/unload (command thread) against inference (NPU threads take it shared).
static std::shared_mutex g_npu_mu;

size_t NpuNet::max_out() const {
    size_t m = 0;
    for (auto& [b, g] : graphs_) m = std::max<size_t>(m, g->out_size);
    return m;
}

size_t NpuNet::max_in() const {
    size_t m = 0;
    for (auto& [b, g] : graphs_) m = std::max<size_t>(m, g->in_size);
    return m;
}

NpuGraph& NpuNet::pick(int frames) {
    for (auto& [b, g] : graphs_) if (b >= frames) return *g;
    return *graphs_.rbegin()->second;
}

int npu_type_bytes(int t) {
    switch (t) {
        case NT_U8: case NT_S8: return 1;
        case NT_U16: case NT_S16: return 2;
        case NT_U32: case NT_S32: case NT_F32: return 4;
        default: return 0;
    }
}

const char* npu_type_name(int t) {
    switch (t) {
        case NT_U8: return "u8";
        case NT_S8: return "s8";
        case NT_U16: return "u16";
        case NT_S16: return "s16";
        case NT_U32: return "u32";
        case NT_S32: return "s32";
        case NT_F32: return "f32";
        default: return "unsupported";
    }
}

float NpuGraph::out_at(const void* out, size_t i) const {
    float q;
    switch (out_type) {
        case NT_U8: q = static_cast<const uint8_t*>(out)[i]; break;
        case NT_S8: q = static_cast<const int8_t*>(out)[i]; break;
        case NT_U16: q = static_cast<const uint16_t*>(out)[i]; break;
        case NT_S16: q = static_cast<const int16_t*>(out)[i]; break;
        case NT_U32: q = float(static_cast<const uint32_t*>(out)[i]); break;
        case NT_S32: q = float(static_cast<const int32_t*>(out)[i]); break;
        case NT_F32: return static_cast<const float*>(out)[i];
        default: return 0.f;
    }
    return (q + zp) / scale;
}

#ifndef AIBOX_FAKE_NPU
// ------------------------------------------------------------------ real RKNN (RK3588)
static bool g_rt_ok = false;
static std::string g_rt_err;
static constexpr int kCores = 3;

static std::string rknn_err(int r) { return "RKNN error " + std::to_string(r); }

bool npu_init(std::string& err) {
    std::unique_lock<std::shared_mutex> lk(g_npu_mu);
    struct stat st;
    if (stat("/dev/dri/renderD129", &st) != 0 && stat("/dev/rknpu", &st) != 0) {
        g_rt_err = "RKNPU device not found (/dev/dri/renderD129)";
        err = g_rt_err;
        return false;
    }
    g_rt_ok = true;
    return true;
}

void npu_deinit() {
    std::unique_lock<std::shared_mutex> lk(g_npu_mu);
    g_rt_ok = false;
}

static void release_graph(NpuGraph& g) {
    // duplicated contexts first, the one that owns the weights last
    for (int k = g.ctx_n - 1; k >= 0; --k) if (g.ctx[k]) rknn_destroy(g.ctx[k]);
    for (auto& c : g.ctx) c = 0;
    g.ctx_n = 0;
}

static int nt_of(rknn_tensor_type t) {
    switch (t) {
        case RKNN_TENSOR_INT8: return NT_S8;
        case RKNN_TENSOR_UINT8: return NT_U8;
        case RKNN_TENSOR_INT16: return NT_S16;
        case RKNN_TENSOR_UINT16: return NT_U16;
        case RKNN_TENSOR_INT32: return NT_S32;
        case RKNN_TENSOR_UINT32: return NT_U32;
        default: return NT_F32;  // float16 / float32 graph outputs: read as float32 (want_float)
    }
}

static std::string dims_str(const rknn_tensor_attr& a) {
    std::string s = "[";
    for (uint32_t i = 0; i < a.n_dims; ++i) s += (i ? "," : "") + std::to_string(a.dims[i]);
    return s + "]";
}

std::shared_ptr<NpuNet> NpuNet::load(const std::map<int, std::string>& files, int in_w, int in_h, int num_classes,
                                     std::string& err, NpuKind kind, int jobs) {
    jobs = std::clamp(jobs, 1, kNpuSlots);
    std::shared_ptr<NpuNet> net(new NpuNet());
    net->in_w = in_w;
    net->in_h = in_h;
    net->num_classes = num_classes;
    net->kind = kind;
    std::unique_lock<std::shared_mutex> lk(g_npu_mu);
    if (!g_rt_ok) { err = g_rt_err.empty() ? "NPU not initialised" : g_rt_err; return nullptr; }
    auto fail = [&](const std::string& m) {
        for (auto& [b, g] : net->graphs_) release_graph(*g);
        net->graphs_.clear();
        err = m;
        return nullptr;
    };
    for (auto& [b, path] : files) {
        net->graphs_[b] = std::make_unique<NpuGraph>();
        NpuGraph& r = *net->graphs_[b];
        r.batch = b;
        int rc = rknn_init(&r.ctx[0], const_cast<char*>(path.c_str()), 0, 0, nullptr);
        if (rc != RKNN_SUCC) { r.ctx[0] = 0; return fail("rknn_init " + path + ": " + rknn_err(rc)); }
        r.ctx_n = 1;
        for (int k = 1; k < jobs; ++k) {
            if ((rc = rknn_dup_context(&r.ctx[0], &r.ctx[k])) != RKNN_SUCC)
                return fail("rknn_dup_context (slot " + std::to_string(k) + ") " + path + ": " + rknn_err(rc));
            r.ctx_n = k + 1;
        }
        for (int k = 0; k < r.ctx_n; ++k)  // slot k -> core k % 3 (NPU thread k uses slot k)
            rknn_set_core_mask(r.ctx[k], rknn_core_mask(1 << (k % kCores)));
        r.jobs = r.ctx_n;
        rknn_input_output_num io{};
        if ((rc = rknn_query(r.ctx[0], RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io))) != RKNN_SUCC || io.n_input != 1 ||
            io.n_output < 1 || io.n_output > 16)
            return fail("rknn_query io " + path + ": expected 1 input and 1..16 outputs");
        rknn_tensor_attr ia{};
        ia.index = 0;
        if ((rc = rknn_query(r.ctx[0], RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia))) != RKNN_SUCC)
            return fail("rknn_query input " + path + ": " + rknn_err(rc));
        // the graph normalises itself (mean/std baked in); we always feed b x in_h x in_w x 3 raw RGB bytes (NHWC)
        if (ia.n_elems != uint32_t(b) * in_h * in_w * 3)
            return fail("input of " + path + " is " + dims_str(ia) + ", not " + std::to_string(b) + "x" +
                        std::to_string(in_h) + "x" + std::to_string(in_w) + "x3");
        r.in_type = NT_U8;
        r.in_scale = 255.f;
        r.in_zp = 0;
        r.raw_pixels = true;
        r.in_fmt = RKNN_TENSOR_NHWC;
        r.in_size = size_t(b) * in_h * in_w * 3;
        size_t off = 0;
        for (uint32_t k = 0; k < io.n_output; ++k) {
            rknn_tensor_attr oa{};
            oa.index = k;
            if ((rc = rknn_query(r.ctx[0], RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa))) != RKNN_SUCC)
                return fail("rknn_query output " + std::to_string(k) + " " + path + ": " + rknn_err(rc));
            int t = nt_of(oa.type);
            const bool fl = t == NT_F32;
            // detector graphs (hybrid quantisation keeps a class branch in float16): their float outputs are
            // sigmoid scores in [0, 1] -> stored as uint8 x 255, so the 8-bit decoders read them unchanged
            // (Embedding / Pose: raw values, kept as float32)
            const bool rq = fl && kind != NpuKind::Embedding && kind != NpuKind::Pose;
            if (rq) t = NT_U8;
            const size_t bytes = size_t(oa.n_elems) * size_t(npu_type_bytes(t));
            NpuOut o;
            o.offset = off;
            o.size = bytes;
            o.type = t;
            if (rq) {
                o.scale = 255.f;
                o.zp = 0;
            } else if (fl || oa.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC || oa.scale <= 0) {
                o.scale = 1.f;
                o.zp = 0;
            } else {  // NOE convention (see npu.hpp)
                o.scale = 1.f / oa.scale;
                o.zp = -oa.zp;
            }
            r.outs.push_back(o);
            r.want_float.push_back(fl ? 1 : 0);
            r.requant.push_back(rq ? 1 : 0);
            off += bytes;
            logf("info", "graph B%d %s in=%s u8 out%u=%s %s scale=%.4g zp=%d", b, path.c_str(), dims_str(ia).c_str(), k,
                 dims_str(oa).c_str(), npu_type_name(t), oa.scale, oa.zp);
        }
        if (kind == NpuKind::Yolo)
            for (auto& o : r.outs)
                if (o.type != NT_S8 && o.type != NT_U8) return fail("expected int8/uint8 outputs for " + path);
        r.out_size = off;
        r.fbuf.resize(size_t(r.ctx_n));
        r.out_type = r.outs[0].type;
        r.out_count = r.outs[0].size / size_t(npu_type_bytes(r.out_type));
        r.scale = r.outs[0].scale;
        r.zp = r.outs[0].zp;
    }
    if (net->graphs_.empty()) { err = "no files"; return nullptr; }
    return net;
}

NpuNet::~NpuNet() {
    std::unique_lock<std::shared_mutex> lk(g_npu_mu);
    for (auto& [b, g] : graphs_) release_graph(*g);
}

static void rknn_check(int rc, const char* what) {
    if (rc == RKNN_SUCC) return;
    logf("error", "FATAL RKNN %s: %s", what, rknn_err(rc).c_str());
    std::exit(2);
}

static rknn_context ctx_of(const NpuGraph& g, int slot) { return g.ctx[slot > 0 && slot < g.ctx_n ? slot : 0]; }

void NpuNet::run(NpuGraph& g, int slot, const void* input) {
    std::shared_lock<std::shared_mutex> lk(g_npu_mu);
    const rknn_context c = ctx_of(g, slot);
    rknn_input in{};
    in.index = 0;
    in.buf = const_cast<void*>(input);
    in.size = uint32_t(g.in_size);
    in.pass_through = 0;
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = g.in_fmt;
    rknn_check(rknn_inputs_set(c, 1, &in), "inputs_set");
    rknn_check(rknn_run(c, nullptr), "run");
}

void NpuNet::fetch(NpuGraph& g, int slot, void* out) {
    std::shared_lock<std::shared_mutex> lk(g_npu_mu);
    const rknn_context c = ctx_of(g, slot);
    // every output of the graph (rknn_outputs_get reads n_output entries, whatever n says): plate_kpt has 9
    rknn_output o[16];
    const uint32_t n = uint32_t(std::min<size_t>(g.outs.size(), 16));
    for (uint32_t k = 0; k < n; ++k) {
        o[k] = rknn_output{};
        o[k].index = k;
        o[k].want_float = g.want_float[k];
        o[k].is_prealloc = 1;
        o[k].buf = static_cast<uint8_t*>(out) + g.outs[k].offset;
        o[k].size = uint32_t(g.outs[k].size);
    }
    // requantised outputs: float32 into this slot's staging buffer first (4 bytes per element)
    const int si = slot > 0 && slot < g.ctx_n ? slot : 0;
    std::vector<float>& fb = g.fbuf[size_t(si)];
    size_t need = 0;
    for (uint32_t k = 0; k < n; ++k) if (g.requant[k]) need += g.outs[k].size;
    if (fb.size() < need) fb.resize(need);
    size_t fo = 0;
    for (uint32_t k = 0; k < n; ++k)
        if (g.requant[k]) {
            o[k].buf = fb.data() + fo;
            o[k].size = uint32_t(g.outs[k].size * sizeof(float));
            fo += g.outs[k].size;
        }
    rknn_check(rknn_outputs_get(c, n, o, nullptr), "outputs_get");
    fo = 0;
    for (uint32_t k = 0; k < n; ++k)
        if (g.requant[k]) {
            uint8_t* dst = static_cast<uint8_t*>(out) + g.outs[k].offset;
            const float* src = fb.data() + fo;
            for (size_t i = 0; i < g.outs[k].size; ++i)
                dst[i] = uint8_t(std::lrint(std::clamp(src[i], 0.f, 1.f) * 255.f));
            fo += g.outs[k].size;
        }
    rknn_outputs_release(c, n, o);
}

void NpuNet::infer(NpuGraph& g, const void* input, void* out) {
    run(g, 0, input);
    fetch(g, 0, out);
}

#else
// ------------------------------------------------------------------ fake NPU (x86 tests)
// Output has the real yolo11_normboxes_int8 layout [B, 4+N, A] (A = anchors of strides 8/16/32) and the same
// dequant (real = (q + zp) / scale), so the decoder, NMS, tracker and protocol are exercised end to end.
// Three objects move on smooth deterministic paths (wall-clock driven); object 1 vanishes ~10% of the time so
// the hold/"held" path is exercised. Object k has class k % N.
bool npu_init(std::string&) { return true; }
void npu_deinit() {}

static int anchors_for(int w, int h) { return (h / 8) * (w / 8) + (h / 16) * (w / 16) + (h / 32) * (w / 32); }

// Fake I/O descriptors per kind, close to the real graphs (pi6 2026-10-16):
//   FaceDet  (yolov8n_face_p1_320): in u8 scale 255 (b1: 258.79, so the quantising LUT is exercised), out s8
//            [B, 20, A] scale ~200 zp ~100
//   Embedding (arcface w600k_r50): in s16 scale ~32767, out s16 scale ~10000 (files named *int8*: s8 127.6 / 40)
std::shared_ptr<NpuNet> NpuNet::load(const std::map<int, std::string>& files, int in_w, int in_h, int num_classes,
                                     std::string& err, NpuKind kind, int jobs) {
    std::shared_ptr<NpuNet> net(new NpuNet());
    net->in_w = in_w;
    net->in_h = in_h;
    net->num_classes = std::max(1, num_classes);
    jobs = std::clamp(jobs, 1, kNpuSlots);
    net->kind = kind;
    const int A = anchors_for(in_w, in_h);
    for (auto& [b, path] : files) {
        struct stat st;
        if (stat(path.c_str(), &st) != 0) { err = "file not found: " + path; return nullptr; }
        auto g = std::make_unique<NpuGraph>();
        g->batch = b;
        const size_t px = size_t(b) * in_w * in_h * 3;
        if (kind == NpuKind::Yolo) {
            g->in_size = px;
            g->out_count = g->out_size = size_t(b) * (4 + net->num_classes) * A;
            g->scale = 255.f;
            g->zp = 128;
        } else if (kind == NpuKind::FaceDet) {
            g->in_type = NT_U8;
            g->in_scale = b == 1 ? 258.79f : 255.f;
            g->in_size = px;
            g->out_type = NT_S8;
            g->out_count = g->out_size = size_t(b) * 20 * A;
            g->scale = 200.f;
            g->zp = 100;
        } else {
            const bool i8 = path.find("int8") != std::string::npos;
            g->in_type = i8 ? NT_S8 : NT_S16;
            g->in_scale = i8 ? 127.6f : 32767.f;
            g->in_size = px * (i8 ? 1 : 2);
            g->out_type = i8 ? NT_S8 : NT_S16;
            g->out_count = size_t(b) * net->num_classes;
            g->out_size = g->out_count * (i8 ? 1 : 2);
            g->scale = i8 ? 40.f : 10000.f;
            g->zp = 0;
        }
        g->outs = {{0, g->out_size, g->scale, g->zp, g->out_type}};
        g->jobs = jobs;
        logf("info", "fake graph B%d %s in=%s out=%zu %s", b, path.c_str(), npu_type_name(g->in_type), g->out_size,
             npu_type_name(g->out_type));
        net->graphs_[b] = std::move(g);
    }
    if (net->graphs_.empty()) { err = "no files"; return nullptr; }
    return net;
}

NpuNet::~NpuNet() {}

static void fake_sleep(int batch) {
    // simulated NPU time; AIBOX_FAKE_NPU_MS_PER_FRAME slows it down to exercise queue drops in tests
    static const double per_frame_ms = [] {
        const char* e = std::getenv("AIBOX_FAKE_NPU_MS_PER_FRAME");
        return e ? std::atof(e) : 0.3;
    }();
    std::this_thread::sleep_for(std::chrono::microseconds(500 + int(1000 * per_frame_ms) * batch));
}

// Face detector: one face per frame whose picture is not (almost) black, at the top centre of the non-zero
// (non-padding) area, with ArcFace-template keypoints; plus a weaker duplicate anchor (removed by NMS).
static void fake_face(const NpuNet& net, const NpuGraph& g, const uint8_t* in, int8_t* o) {
    const int W = net.in_w, H = net.in_h, A = anchors_for(W, H);
    std::memset(o, -128, g.out_size);
    auto q = [&](float real) { return int8_t(std::clamp(int(std::lround(real * g.scale)) - g.zp, -128, 127)); };
    static const float kp[5][2] = {{0.342f, 0.462f}, {0.657f, 0.460f}, {0.500f, 0.640f}, {0.371f, 0.825f},
                                   {0.632f, 0.823f}};
    for (int b = 0; b < g.batch; ++b) {
        const uint8_t* p = in + size_t(b) * W * H * 3;
        int x0 = W, y0 = H, x1 = -1, y1 = -1;
        long long sum = 0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const uint8_t* px = p + (size_t(y) * W + x) * 3;
                const int v = px[0] + px[1] + px[2];
                sum += v;
                if (v > 12) { x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y); }
            }
        if (x1 < 0 || sum < 8LL * W * H) continue;  // black picture: no face
        const float cw = float(x1 - x0 + 1), ch = float(y1 - y0 + 1);
        const float fw = 0.30f * cw, fh = std::min(1.25f * fw, 0.8f * ch);
        const float fx = x0 + cw / 2 - fw / 2, fy = y0 + 0.06f * ch;
        int8_t* r = o + size_t(b) * 20 * A;
        for (int d = 0; d < 2; ++d) {
            const int a = 37 + 11 * b + d;
            const float off = d * 0.01f * fw;
            const float v[4] = {(fx + off) / W, fy / H, (fx + off + fw) / W, (fy + fh) / H};
            for (int k = 0; k < 4; ++k) r[size_t(k) * A + a] = q(v[k]);
            r[size_t(4) * A + a] = q(d ? 0.70f : 0.90f);
            for (int k = 0; k < 5; ++k) {
                r[size_t(5 + 3 * k) * A + a] = q((fx + off + kp[k][0] * fw) / W);
                r[size_t(6 + 3 * k) * A + a] = q((fy + kp[k][1] * fh) / H);
                r[size_t(7 + 3 * k) * A + a] = q(0.95f);
            }
        }
    }
}

// Embedding: a fixed random projection of the (quantised) input, so equal pictures give equal vectors.
static void fake_embedding(const NpuNet& net, const NpuGraph& g, const uint8_t* in, uint8_t* out) {
    const int D = net.num_classes;
    const size_t n = size_t(net.in_w) * net.in_h * 3;
    const int ib = npu_type_bytes(g.in_type), ob = npu_type_bytes(g.out_type);
    for (int b = 0; b < g.batch; ++b) {
        std::vector<float> v(size_t(D), 0.f);
        for (size_t i = 0; i < n; i += 29) {
            const size_t e = size_t(b) * n + i;
            const float x = (ib == 1 ? float(reinterpret_cast<const int8_t*>(in)[e])
                                     : float(reinterpret_cast<const int16_t*>(in)[e])) / g.in_scale;
            uint32_t h = uint32_t(i) * 2654435761u;
            for (int k = 0; k < D; ++k) {
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                v[size_t(k)] += (h & 1) ? x : -x;
            }
        }
        float m = 0;
        for (float f : v) m = std::max(m, std::fabs(f));
        for (int k = 0; k < D; ++k) {
            const float real = m > 0 ? 3.f * v[size_t(k)] / m : 0.f;
            const int q = int(std::lround(real * g.scale)) - g.zp;
            const size_t e = size_t(b) * D + k;
            if (ob == 1) reinterpret_cast<int8_t*>(out)[e] = int8_t(std::clamp(q, -128, 127));
            else reinterpret_cast<int16_t*>(out)[e] = int16_t(std::clamp(q, -32768, 32767));
        }
    }
}

void NpuNet::infer(NpuGraph& g, const void* input, void* out) {
    if (kind == NpuKind::FaceDet) {
        fake_face(*this, g, static_cast<const uint8_t*>(input), static_cast<int8_t*>(out));
        fake_sleep(g.batch);
        return;
    }
    if (kind == NpuKind::Embedding) {
        fake_embedding(*this, g, static_cast<const uint8_t*>(input), static_cast<uint8_t*>(out));
        fake_sleep(g.batch);
        return;
    }
    const int N = num_classes, A = anchors_for(in_w, in_h), C = 4 + N;
    int8_t* o = static_cast<int8_t*>(out);
    std::memset(o, -128, g.out_size);  // real 0 everywhere
    auto q = [&](float real) { return int8_t(std::clamp(int(std::lround(real * g.scale)) - g.zp, -128, 127)); };
    const double t = mono_ms() / 1000.0;
    const int gw = in_w / 8, gh = in_h / 8;
    for (int b = 0; b < g.batch; ++b) {
        int8_t* p = o + size_t(b) * C * A;
        for (int k = 0; k < 3; ++k) {
            if (k == 1 && std::fmod(t, 5.0) < 0.5) continue;  // brief detection gap
            const float cx = float(0.5 + 0.3 * std::sin(0.4 * t + 2.1 * k));
            const float cy = float(0.5 + 0.2 * std::cos(0.3 * t + 1.3 * k));
            const float bw = 0.10f + 0.02f * k, bh = 0.28f - 0.04f * k;
            const float score = 0.85f - 0.1f * k;
            const int gx = std::clamp(int(cx * gw), 0, gw - 2), gy = std::clamp(int(cy * gh), 0, gh - 1);
            for (int d = 0; d < 2; ++d) {  // second, weaker anchor overlapping the first: removed by NMS
                const int a = gy * gw + gx + d;
                const float off = d * 0.004f;
                p[0 * A + a] = q(cx + off);
                p[1 * A + a] = q(cy);
                p[2 * A + a] = q(bw);
                p[3 * A + a] = q(bh);
                p[(4 + k % N) * A + a] = q(score - 0.2f * d);
            }
        }
    }
    fake_sleep(g.batch);
}

void NpuNet::run(NpuGraph& g, int slot, const void* input) {
    auto& o = g.fake_out[std::clamp(slot, 0, kNpuSlots - 1)];
    o.resize(g.out_size);
    infer(g, input, o.data());
}

void NpuNet::fetch(NpuGraph& g, int slot, void* out) {
    const auto& o = g.fake_out[std::clamp(slot, 0, kNpuSlots - 1)];
    std::memcpy(out, o.data(), std::min(o.size(), g.out_size));
}
#endif

}  // namespace aibox
