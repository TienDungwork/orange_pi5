#include "face.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "../image.hpp"

namespace aibox {

int face_anchors(int in_w, int in_h) {
    return (in_h / 8) * (in_w / 8) + (in_h / 16) * (in_w / 16) + (in_h / 32) * (in_w / 32);
}

bool face_dfl_outs(const NpuGraph& g, int A, int& box, int& score, int& kps) {
    box = score = kps = -1;
    if (g.outs.size() != 3) return false;
    for (int k = 0; k < 3; ++k) {
        const size_t n = g.outs[size_t(k)].size, per = size_t(g.batch) * A;  // all tensors are 8-bit
        if (n == per * 64) box = k;
        else if (n == per) score = k;
        else if (n == per * 15) kps = k;
    }
    return box >= 0 && score >= 0 && kps >= 0;
}

bool face_p26_outs(const NpuGraph& g, int A, int& box, int& score, int& kps) {
    box = score = kps = -1;
    if (g.outs.size() != 3) return false;
    for (int k = 0; k < 3; ++k) {
        const size_t n = g.outs[size_t(k)].size, per = size_t(g.batch) * A;  // all tensors are 8-bit
        if (n == per * 4) box = k;
        else if (n == per) score = k;
        else if (n == per * 10) kps = k;
    }
    return box >= 0 && score >= 0 && kps >= 0;
}

bool face_det_load(ModelRt& m) {
    const auto& s = m.spec;
    const bool dfl = s.out_format == "yolov8_face_dfl", p26 = s.out_format == "yolo26_pose";
    if (!s.out_format.empty() && s.out_format != "yolov8_face_p1" && !dfl && !p26) {
        m.error = "unsupported output format " + s.out_format;
        return false;
    }
    if (!s.layout.empty() && s.layout != "NHWC") { m.error = "face_det input must be NHWC"; return false; }
    if (s.in_w % 32 || s.in_h % 32) { m.error = "input size must be a multiple of 32"; return false; }
    if (s.files.empty()) { m.error = "no files"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, 1, err, NpuKind::FaceDet, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    const size_t A = size_t(face_anchors(s.in_w, s.in_h));
    for (auto& [b, g] : net->graphs()) {
        if (dfl) {
            int bi, si, ki;
            if (!face_dfl_outs(*g, int(A), bi, si, ki)) {
                m.error = "outputs of " + s.files.at(b) + " are not box [" + std::to_string(b) + ", 64, " + std::to_string(A) +
                          "] + score [" + std::to_string(b) + ", 1, " + std::to_string(A) + "] + kps [" + std::to_string(b) +
                          ", 15, " + std::to_string(A) + "] 8-bit (yolov8_face_dfl)";
                return false;
            }
            continue;
        }
        if (p26) {
            int bi, si, ki;
            if (!face_p26_outs(*g, int(A), bi, si, ki)) {
                m.error = "outputs of " + s.files.at(b) + " are not box [" + std::to_string(b) + ", 4, " + std::to_string(A) +
                          "] + score [" + std::to_string(b) + ", 1, " + std::to_string(A) + "] + kps [" + std::to_string(b) +
                          ", 10, " + std::to_string(A) + "] 8-bit (yolo26_pose)";
                return false;
            }
            continue;
        }
        if (g->outs.size() != 1 || g->out_count != size_t(b) * 20 * A) {
            m.error = "output of " + s.files.at(b) + " has " + std::to_string(g->out_count) + " elements, not [" +
                      std::to_string(b) + ", 20, " + std::to_string(A) + "] (input size wrong?)";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

bool embedding_load(ModelRt& m) {
    const auto& s = m.spec;
    if (s.files.empty()) { m.error = "no files"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, s.dim > 0 ? s.dim : 512, err, NpuKind::Embedding, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    int dim = s.dim;
    for (auto& [b, g] : net->graphs()) {
        if (dim <= 0) dim = int(g->out_count / size_t(b));
        if (dim <= 0 || g->out_count != size_t(b) * dim) {
            m.error = "output of " + s.files.at(b) + " has " + std::to_string(g->out_count) + " elements, not " +
                      std::to_string(b) + " x " + std::to_string(dim);
            return false;
        }
    }
    net->num_classes = dim;
    m.net = std::move(net);
    return true;
}

// ------------------------------------------------------------------ input packing
void make_lut(const NpuGraph& g, float a, float b, InputLut& lut) {
    lut.type = g.in_type;
    int lo = 0, hi = 255;
    switch (g.in_type) {
        case NT_S8: lo = -128; hi = 127; break;
        case NT_U16: lo = 0; hi = 65535; break;
        case NT_S16: lo = -32768; hi = 32767; break;
        case NT_U32: case NT_S32: lo = INT32_MIN; hi = INT32_MAX; break;
        default: break;
    }
    for (int p = 0; p < 256; ++p) {
        const float real = p * a + b;
        lut.qf[p] = real;
        if (g.raw_pixels) { lut.qi[p] = p; continue; }  // RKNN: the graph normalises raw RGB bytes itself
        const double q = std::nearbyint(double(real) * g.in_scale - g.in_zp);
        lut.qi[p] = int32_t(std::clamp(q, double(lo), double(hi)));
    }
}

static inline void put(const InputLut& L, void* dst, size_t i, uint8_t p) {
    switch (L.type) {
        case NT_U8: static_cast<uint8_t*>(dst)[i] = uint8_t(L.qi[p]); break;
        case NT_S8: static_cast<int8_t*>(dst)[i] = int8_t(L.qi[p]); break;
        case NT_U16: static_cast<uint16_t*>(dst)[i] = uint16_t(L.qi[p]); break;
        case NT_S16: static_cast<int16_t*>(dst)[i] = int16_t(L.qi[p]); break;
        case NT_U32: static_cast<uint32_t*>(dst)[i] = uint32_t(L.qi[p]); break;
        case NT_S32: static_cast<int32_t*>(dst)[i] = L.qi[p]; break;
        case NT_F32: static_cast<float*>(dst)[i] = L.qf[p]; break;
        default: break;
    }
}

Letterbox pack_face_input(const InputLut& lut, const uint8_t* rgb, int w, int h, int in_w, int in_h, void* dst,
                          int index) {
    const Letterbox lb = make_letterbox(w, h, in_w, in_h);
    std::vector<uint8_t> canvas(size_t(in_w) * in_h * 3, 0);
    resize_rgb_aa(rgb, w, h, canvas.data() + (size_t(lb.py) * in_w + lb.px) * 3, in_w * 3, lb.cw, lb.ch);
    const size_t base = size_t(index) * canvas.size();
    if (lut.type == NT_U8 && lut.qi[255] == 255 && lut.qi[0] == 0 && lut.qi[128] == 128) {  // identity (scale 255)
        std::memcpy(static_cast<uint8_t*>(dst) + base, canvas.data(), canvas.size());
    } else {
        for (size_t i = 0; i < canvas.size(); ++i) put(lut, dst, base + i, canvas[i]);
    }
    return lb;
}

void pack_embedding_input(const InputLut& lut, const uint8_t* rgb, int in_w, int in_h, bool nchw, void* dst,
                          int index) {
    const size_t plane = size_t(in_w) * in_h, base = size_t(index) * plane * 3;
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) put(lut, dst, base + (nchw ? c * plane + i : i * 3 + c), rgb[i * 3 + c]);
}

void pack_blank(const InputLut& lut, size_t frame_elems, int from, int to, void* dst) {
    // real 0: the pixel byte whose real value is closest to 0
    int p0 = 0;
    for (int p = 1; p < 256; ++p) if (std::fabs(lut.qf[p]) < std::fabs(lut.qf[p0])) p0 = p;
    for (size_t i = size_t(from) * frame_elems; i < size_t(to) * frame_elems; ++i) put(lut, dst, i, uint8_t(p0));
}

// ------------------------------------------------------------------ decode
// yolov8_face_dfl: box = DFL logits (softmax over 16 bins per side l t r b, expectation in strides from the anchor
// centre (gx+0.5, gy+0.5)*s), score after sigmoid (uint8 or int8; read at the centre of its 8-bit step, as for coco6),
// kps raw: channel 3k = x, 3k+1 = y -> (2*raw + g) * s with the integer cell g, 3k+2 = visibility (unused).
static void face_dfl_cand(const NpuGraph& g, const void* out, int index, int in_w, int in_h, float conf,
                          const Letterbox& lb, float ox, float oy, std::vector<Face>& cand) {
    const int A = face_anchors(in_w, in_h);
    int bi, si, ki;
    if (!face_dfl_outs(g, A, bi, si, ki)) return;
    const NpuOut &bq = g.outs[size_t(bi)], &sq = g.outs[size_t(si)], &kq = g.outs[size_t(ki)];
    const uint8_t* base = static_cast<const uint8_t*>(out);
    const int8_t* box = reinterpret_cast<const int8_t*>(base + bq.offset) + size_t(index) * 64 * A;
    const uint8_t* sc = base + sq.offset + size_t(index) * A;
    const int8_t* kp = reinterpret_cast<const int8_t*>(base + kq.offset) + size_t(index) * 15 * A;
    const bool su8 = sq.type == NT_U8;
    const int qthr = int(std::ceil(conf * sq.scale - sq.zp - 0.5f));
    float ex[256];
    for (int q = -128; q < 128; ++q) ex[q + 128] = std::exp(std::min(80.f, (q + bq.zp) / bq.scale));
    const float kinv = 1.f / kq.scale;
    const int g0w = in_w / 8, g0 = g0w * (in_h / 8), g1w = in_w / 16, g1 = g0 + g1w * (in_h / 16), g2w = in_w / 32;
    for (int a = 0; a < A; ++a) {
        const int q = su8 ? int(sc[a]) : int(reinterpret_cast<const int8_t*>(sc)[a]);
        if (q < qthr) continue;
        int gx, gy;
        float st;
        if (a < g0) { gx = a % g0w; gy = a / g0w; st = 8; }
        else if (a < g1) { gx = (a - g0) % g1w; gy = (a - g0) / g1w; st = 16; }
        else { gx = (a - g1) % g2w; gy = (a - g1) / g2w; st = 32; }
        float d[4];
        for (int k = 0; k < 4; ++k) {
            float sum = 0, acc = 0;
            for (int j = 0; j < 16; ++j) {
                const float e = ex[box[size_t(k * 16 + j) * A + a] + 128];
                sum += e;
                acc += e * float(j);
            }
            d[k] = sum > 0 ? acc / sum : 0.f;
        }
        const float cx = (gx + 0.5f) * st, cy = (gy + 0.5f) * st;
        auto X = [&](float v) { return (v - lb.px) / lb.s + ox; };
        auto Y = [&](float v) { return (v - lb.py) / lb.s + oy; };
        Face f;
        f.score = std::min(1.f, (q + sq.zp + 0.5f) / sq.scale);
        f.x1 = X(cx - d[0] * st); f.y1 = Y(cy - d[1] * st); f.x2 = X(cx + d[2] * st); f.y2 = Y(cy + d[3] * st);
        for (int k = 0; k < 5; ++k) {
            const float rx = (kp[size_t(3 * k) * A + a] + kq.zp) * kinv, ry = (kp[size_t(3 * k + 1) * A + a] + kq.zp) * kinv;
            f.kps[2 * k] = X((2.f * rx + float(gx)) * st);
            f.kps[2 * k + 1] = Y((2.f * ry + float(gy)) * st);
        }
        if (f.x2 - f.x1 >= 1 && f.y2 - f.y1 >= 1) cand.push_back(f);
    }
}

// yolo26_pose (YOLO26n-pose one2one head, reg_max 1, cut before every decode step): box = l t r b distances in
// strides from the anchor centre (gx+0.5, gy+0.5)*s (no DFL), score after sigmoid (uint8 or int8), kps = raw x, y of
// the 5 points (channel 2k = x, 2k+1 = y; no visibility) -> (raw + g + 0.5) * s.
static void face_p26_cand(const NpuGraph& g, const void* out, int index, int in_w, int in_h, float conf,
                          const Letterbox& lb, float ox, float oy, std::vector<Face>& cand) {
    const int A = face_anchors(in_w, in_h);
    int bi, si, ki;
    if (!face_p26_outs(g, A, bi, si, ki)) return;
    const NpuOut &bq = g.outs[size_t(bi)], &sq = g.outs[size_t(si)], &kq = g.outs[size_t(ki)];
    const uint8_t* base = static_cast<const uint8_t*>(out);
    const int8_t* box = reinterpret_cast<const int8_t*>(base + bq.offset) + size_t(index) * 4 * A;
    const uint8_t* sc = base + sq.offset + size_t(index) * A;
    const int8_t* kp = reinterpret_cast<const int8_t*>(base + kq.offset) + size_t(index) * 10 * A;
    const bool su8 = sq.type == NT_U8;
    const int qthr = int(std::ceil(conf * sq.scale - sq.zp - 0.5f));
    const float binv = 1.f / bq.scale, kinv = 1.f / kq.scale;
    const int g0w = in_w / 8, g0 = g0w * (in_h / 8), g1w = in_w / 16, g1 = g0 + g1w * (in_h / 16), g2w = in_w / 32;
    for (int a = 0; a < A; ++a) {
        const int q = su8 ? int(sc[a]) : int(reinterpret_cast<const int8_t*>(sc)[a]);
        if (q < qthr) continue;
        int gx, gy;
        float st;
        if (a < g0) { gx = a % g0w; gy = a / g0w; st = 8; }
        else if (a < g1) { gx = (a - g0) % g1w; gy = (a - g0) / g1w; st = 16; }
        else { gx = (a - g1) % g2w; gy = (a - g1) / g2w; st = 32; }
        float d[4];
        for (int k = 0; k < 4; ++k) d[k] = (box[size_t(k) * A + a] + bq.zp) * binv;
        const float cx = (gx + 0.5f) * st, cy = (gy + 0.5f) * st;
        auto X = [&](float v) { return (v - lb.px) / lb.s + ox; };
        auto Y = [&](float v) { return (v - lb.py) / lb.s + oy; };
        Face f;
        f.score = std::min(1.f, (q + sq.zp + 0.5f) / sq.scale);
        f.x1 = X(cx - d[0] * st); f.y1 = Y(cy - d[1] * st); f.x2 = X(cx + d[2] * st); f.y2 = Y(cy + d[3] * st);
        for (int k = 0; k < 5; ++k) {
            const float rx = (kp[size_t(2 * k) * A + a] + kq.zp) * kinv, ry = (kp[size_t(2 * k + 1) * A + a] + kq.zp) * kinv;
            f.kps[2 * k] = X((rx + float(gx) + 0.5f) * st);
            f.kps[2 * k + 1] = Y((ry + float(gy) + 0.5f) * st);
        }
        if (f.x2 - f.x1 >= 1 && f.y2 - f.y1 >= 1) cand.push_back(f);
    }
}

void face_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, float conf, float nms_iou,
                 const Letterbox& lb, float ox, float oy, std::vector<Face>& faces) {
    faces.clear();
    const size_t A = size_t(face_anchors(in_w, in_h)), base = size_t(index) * 20 * A;
    std::vector<Face> cand;
    int bi, si, ki;
    if (g.outs.size() == 3 && face_p26_outs(g, int(A), bi, si, ki)) face_p26_cand(g, out, index, in_w, in_h, conf, lb, ox, oy, cand);
    else if (g.outs.size() == 3) face_dfl_cand(g, out, index, in_w, in_h, conf, lb, ox, oy, cand);
    else for (size_t a = 0; a < A; ++a) {
        const float s = g.out_at(out, base + 4 * A + a);
        if (s < conf) continue;
        Face f;
        f.score = std::min(1.f, s);
        auto X = [&](size_t row) { return (g.out_at(out, base + row * A + a) * in_w - lb.px) / lb.s + ox; };
        auto Y = [&](size_t row) { return (g.out_at(out, base + row * A + a) * in_h - lb.py) / lb.s + oy; };
        f.x1 = X(0); f.y1 = Y(1); f.x2 = X(2); f.y2 = Y(3);
        for (size_t k = 0; k < 5; ++k) { f.kps[2 * k] = X(5 + 3 * k); f.kps[2 * k + 1] = Y(6 + 3 * k); }
        if (f.x2 - f.x1 >= 1 && f.y2 - f.y1 >= 1) cand.push_back(f);
    }
    std::sort(cand.begin(), cand.end(), [](const Face& a, const Face& b) { return a.score > b.score; });
    std::vector<char> dead(cand.size(), 0);
    for (size_t i = 0; i < cand.size(); ++i) {
        if (dead[i]) continue;
        const Face& a = cand[i];
        for (size_t j = i + 1; j < cand.size(); ++j)
            if (!dead[j] && bt::iou_xyxy({a.x1, a.y1, a.x2, a.y2}, {cand[j].x1, cand[j].y1, cand[j].x2, cand[j].y2}) > nms_iou)
                dead[j] = 1;
        faces.push_back(a);
    }
}

float face_quality(const Face& f) {
    const float s_score = std::clamp(f.score / 0.8f, 0.f, 1.f);
    const float s_size = std::clamp((f.x2 - f.x1) / 64.f, 0.f, 1.f);
    // rotate the keypoints so that the eye line is horizontal (roll is undone by the alignment anyway)
    const float lx = f.kps[0], ly = f.kps[1], rx = f.kps[2], ry = f.kps[3];
    const float de = std::hypot(rx - lx, ry - ly);
    if (de < 1.f || rx <= lx) return 0.f;  // eyes collapsed or swapped: profile / bad keypoints
    const float c = (rx - lx) / de, s = (ry - ly) / de;
    auto rot = [&](int k, float& x, float& y) {
        const float dx = f.kps[2 * k] - lx, dy = f.kps[2 * k + 1] - ly;
        x = c * dx + s * dy;
        y = -s * dx + c * dy;
    };
    float nx, ny, mlx, mly, mrx, mry;
    rot(2, nx, ny);
    rot(3, mlx, mly);
    rot(4, mrx, mry);
    const float ex = de / 2, mx = (mlx + mrx) / 2, my = (mly + mry) / 2;  // eye midpoint (ex, 0)
    const float yaw = std::max(std::fabs(nx - ex), std::fabs(mx - ex) * 0.5f) / de;  // 0 frontal, ~0.5 profile
    const float pitch = my > 1e-3f ? ny / my : -1.f;  // nose between eyes (0) and mouth (1): ~0.5 frontal
    const float s_yaw = std::clamp(1.f - yaw / 0.4f, 0.f, 1.f);
    const float s_pitch = std::clamp(1.f - std::fabs(pitch - 0.5f) / 0.35f, 0.f, 1.f);
    return s_score * s_size * s_yaw * s_pitch;
}

void face_align(const uint8_t* rgb, int w, int h, float ox, float oy, const float kps[10], int size, uint8_t* out) {
    static const float tpl[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
                                  41.5493f, 92.3655f, 70.7299f, 92.2041f};
    float dst[10];
    for (int i = 0; i < 10; ++i) dst[i] = tpl[i] * size / 112.f;
    float M[6];
    similarity_fit(kps, dst, 5, M);
    warp_similarity_rgb(rgb, w, h, ox, oy, M, out, size, size);
}

void embedding_vec(const NpuGraph& g, const void* out, int index, int dim, std::vector<float>& v) {
    v.resize(size_t(dim));
    double n = 0;
    for (int k = 0; k < dim; ++k) {
        v[size_t(k)] = g.out_at(out, size_t(index) * dim + k);
        n += double(v[size_t(k)]) * v[size_t(k)];
    }
    const float inv = n > 0 ? float(1.0 / std::sqrt(n)) : 0.f;
    for (auto& x : v) x *= inv;
}

}  // namespace aibox
