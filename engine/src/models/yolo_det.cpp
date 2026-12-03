#include "yolo_det.hpp"

#include <algorithm>
#include <cmath>

namespace aibox {

int yolo_anchors(const NpuGraph& g, int num_classes) {
    if (g.outs.size() == 3) {  // yolox_int8: [B, 4, A] + [B, 1, A] + [B, N, A]
        const size_t per = size_t(g.batch) * (5 + num_classes);
        return per ? int(g.out_size / per) : 0;
    }
    if (g.outs.size() == 2) {  // yolo11_dfl_int8: [B, 64, A] + [B, N, A]
        const size_t per = size_t(g.batch) * (64 + num_classes);
        return per ? int(g.out_size / per) : 0;
    }
    const size_t per = size_t(g.batch) * (4 + num_classes);
    return per ? int(g.out_size / per) : 0;
}

int yolo_expected_anchors(int in_w, int in_h, bool p34) {
    return (in_h / 8) * (in_w / 8) + (in_h / 16) * (in_w / 16) + (p34 ? 0 : (in_h / 32) * (in_w / 32));
}

bool yolo_dfl_outs(const NpuGraph& g, int num_classes, int A, int& box, int& cls) {
    box = cls = -1;
    if (g.outs.size() != 2) return false;
    const size_t nb = size_t(g.batch) * 64 * A, nc = size_t(g.batch) * num_classes * A;
    for (int k = 0; k < 2; ++k) {
        if (g.outs[size_t(k)].size == nb && box < 0) box = k;
        else if (g.outs[size_t(k)].size == nc && cls < 0) cls = k;
    }
    return box >= 0 && cls >= 0;
}

bool yolox_outs(const NpuGraph& g, int num_classes, int A, int& reg, int& obj, int& cls) {
    reg = obj = cls = -1;
    if (g.outs.size() != 3) return false;
    // by size; ties (N == 1 or 4) resolved by the cfg output order reg, obj, cls
    const size_t nr = size_t(g.batch) * 4 * A, no = size_t(g.batch) * A, nc = size_t(g.batch) * num_classes * A;
    for (int k = 0; k < 3; ++k) {
        const NpuOut& o = g.outs[size_t(k)];
        if (o.type != NT_S8 && o.type != NT_U8) return false;
        if (o.size == nr && reg < 0) reg = k;
        else if (o.size == no && obj < 0) obj = k;
        else if (o.size == nc && cls < 0) cls = k;
    }
    return reg >= 0 && obj >= 0 && cls >= 0;
}

bool yolo_load(ModelRt& m) {
    const auto& s = m.spec;
    // yolo11_dfl_p34: the same two tensors from a P3/P4 model (strides 8 and 16 only, e.g. the pi5 ALPR vehicle
    // detector); the decoder walks the grids in order, so only the anchor count differs
    const bool p34 = s.out_format == "yolo11_dfl_p34";
    const bool dfl = s.out_format == "yolo11_dfl_int8" || p34;
    const bool yolox = s.out_format == "yolox_int8";
    if (!s.out_format.empty() && s.out_format != "yolo11_normboxes_int8" && !dfl && !yolox) {
        m.error = "unsupported output format " + s.out_format;
        return false;
    }
    if (s.classes.empty()) { m.error = "no classes"; return false; }
    if (s.in_w % 32 || s.in_h % 32) { m.error = "input size must be a multiple of 32"; return false; }
    if (s.files.empty()) { m.error = "no files"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, int(s.classes.size()), err, NpuKind::Yolo, opts().npu_threads);
    if (!net) { m.error = err; return false; }
    const int N = int(s.classes.size());
    const int A_expect = yolo_expected_anchors(s.in_w, s.in_h, p34);
    for (auto& [b, path] : s.files) {
        NpuGraph& g = net->pick(b);
        const int A = yolo_anchors(g, N);
        if (yolox) {
            int ri, oi, ci;
            if (A != A_expect || !yolox_outs(g, N, A, ri, oi, ci)) {
                m.error = "outputs of " + path + " are not reg [" + std::to_string(g.batch) + ", 4, " +
                          std::to_string(A_expect) + "] + obj [.., 1, ..] + cls [.., " + std::to_string(N) +
                          ", ..] int8/uint8 (yolox_int8)";
                return false;
            }
            continue;
        }
        if (dfl) {
            int bi, ci;
            if (A != A_expect || !yolo_dfl_outs(g, N, A, bi, ci)) {
                m.error = "outputs of " + path + " are not [" + std::to_string(g.batch) + ", 64, " +
                          std::to_string(A_expect) + "] + [" + std::to_string(g.batch) + ", " + std::to_string(N) + ", " +
                          std::to_string(A_expect) + "] int8 (" + s.out_format + ")";
                return false;
            }
            continue;
        }
        if (g.outs.size() != 1 || size_t(g.batch) * (4 + N) * A != g.out_size || A != A_expect) {
            m.error = "output size " + std::to_string(g.out_size) + " of " + path + " is not [" + std::to_string(g.batch) +
                      ", 4+" + std::to_string(N) + ", " + std::to_string(A_expect) + "] (classes/input size wrong?)";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

static void nms_unletterbox(std::vector<Det>& cand, float nms_iou, const Letterbox& lb, int sw, int sh, std::vector<Det>& out);

void yolo_decode(const int8_t* p, int A, int N, float scale, int zp, int in_w, int in_h, float conf, float nms_iou,
                 const std::vector<char>& allowed, const Letterbox& lb, int sw, int sh, std::vector<Det>& out) {
    out.clear();
    const float inv = 1.f / scale;
    const int qthr = int(std::ceil(conf * scale - zp));
    std::vector<Det> cand;
    if (N == 1) {  // fast path (= the production single-class decoder)
        if (!allowed.empty() && !allowed[0]) return;
        const int8_t* ps = p + 4 * A;
        for (int a = 0; a < A; ++a) {
            if (ps[a] < qthr) continue;
            const float cx = (p[a] + zp) * inv * in_w, cy = (p[A + a] + zp) * inv * in_h;
            const float bw = (p[2 * A + a] + zp) * inv * in_w, bh = (p[3 * A + a] + zp) * inv * in_h;
            cand.push_back({cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, (ps[a] + zp) * inv, 0});
        }
    } else {
        std::vector<int8_t> best(size_t(A), int8_t(-128));
        std::vector<int16_t> bestc(size_t(A), -1);
        for (int c = 0; c < N; ++c) {
            if (!allowed.empty() && !allowed[c]) continue;
            const int8_t* ps = p + size_t(4 + c) * A;
            for (int a = 0; a < A; ++a)
                if (ps[a] >= qthr && (bestc[a] < 0 || ps[a] > best[a])) { best[a] = ps[a]; bestc[a] = int16_t(c); }
        }
        for (int a = 0; a < A; ++a) {
            if (bestc[a] < 0) continue;
            const float cx = (p[a] + zp) * inv * in_w, cy = (p[A + a] + zp) * inv * in_h;
            const float bw = (p[2 * A + a] + zp) * inv * in_w, bh = (p[3 * A + a] + zp) * inv * in_h;
            cand.push_back({cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, (best[a] + zp) * inv, bestc[a]});
        }
    }
    nms_unletterbox(cand, nms_iou, lb, sw, sh, out);
}

// class-aware NMS on input-pixel boxes, then letterbox undone and clamped to the decoded frame
static void nms_unletterbox(std::vector<Det>& cand, float nms_iou, const Letterbox& lb, int sw, int sh, std::vector<Det>& out) {
    std::sort(cand.begin(), cand.end(), [](const Det& a, const Det& b) { return a.score > b.score; });
    std::vector<char> dead(cand.size(), 0);
    for (size_t i = 0; i < cand.size(); ++i) {
        if (dead[i]) continue;
        const Det& a = cand[i];
        for (size_t j = i + 1; j < cand.size(); ++j)
            if (!dead[j] && cand[j].cls == a.cls &&
                bt::iou_xyxy({a.x1, a.y1, a.x2, a.y2}, {cand[j].x1, cand[j].y1, cand[j].x2, cand[j].y2}) > nms_iou)
                dead[j] = 1;
        Det b = a;
        b.x1 = std::clamp((b.x1 - lb.px) / lb.s, 0.f, float(sw));
        b.x2 = std::clamp((b.x2 - lb.px) / lb.s, 0.f, float(sw));
        b.y1 = std::clamp((b.y1 - lb.py) / lb.s, 0.f, float(sh));
        b.y2 = std::clamp((b.y2 - lb.py) / lb.s, 0.f, float(sh));
        if (b.x2 - b.x1 >= 1 && b.y2 - b.y1 >= 1) out.push_back(b);
    }
}

template <typename T>
static void best_class(const T* cls, int A, int N, int qthr, const std::vector<char>& allowed, std::vector<int>& best,
                       std::vector<int16_t>& bestc) {
    for (int c = 0; c < N; ++c) {
        if (!allowed.empty() && !allowed[c]) continue;
        const T* ps = cls + size_t(c) * A;
        for (int a = 0; a < A; ++a)
            if (int(ps[a]) >= qthr && (bestc[a] < 0 || int(ps[a]) > best[a])) { best[a] = ps[a]; bestc[a] = int16_t(c); }
    }
}

void yolo_dfl_decode(const int8_t* box, const NpuOut& bq, const void* cls, const NpuOut& cq, int A, int N,
                     int in_w, int in_h, float conf, float nms_iou, const std::vector<char>& allowed,
                     const Letterbox& lb, int sw, int sh, std::vector<Det>& out) {
    out.clear();
    // Scores are read at the centre of their quantisation step ((q + zp + 0.5) / scale) and thresholded the same way.
    // The 8-bit score levels sit ~0.05 apart; the level meaning 0.5 decodes to 0.4991 in this graph (0.5014 in the
    // old "mix" one), so a plain >= 0.5 test dropped that whole level: ~11 % fewer people at camera conf 0.5, and
    // the tracker's new-track threshold (0.5) would reject them too.
    const int qthr = int(std::ceil(conf * cq.scale - cq.zp - 0.5f));
    std::vector<int> best(size_t(A), -1000);
    std::vector<int16_t> bestc(size_t(A), -1);
    if (cq.type == NT_U8) best_class(static_cast<const uint8_t*>(cls), A, N, qthr, allowed, best, bestc);
    else best_class(static_cast<const int8_t*>(cls), A, N, qthr, allowed, best, bestc);
    // anchor grids: stride 8, 16, 32, row-major (P3/P4 graphs: A ends after the stride-16 grid)
    const int g0w = in_w / 8, g0 = g0w * (in_h / 8), g1w = in_w / 16, g1 = g0 + g1w * (in_h / 16), g2w = in_w / 32;
    // softmax over the 16 bins: exp of the dequantised logit from a table (q -> exp(real)); int8 logits keep
    // |real| <= 128 / scale, so no max-subtraction is needed for the usual scales (>= 2)
    float ex[256];
    for (int q = -128; q < 128; ++q) ex[q + 128] = std::exp(std::min(80.f, (q + bq.zp) / bq.scale));
    const float cinv = 1.f / cq.scale;
    std::vector<Det> cand;
    for (int a = 0; a < A; ++a) {
        if (bestc[a] < 0) continue;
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
        cand.push_back({cx - d[0] * st, cy - d[1] * st, cx + d[2] * st, cy + d[3] * st, (best[a] + cq.zp + 0.5f) * cinv, bestc[a]});
    }
    nms_unletterbox(cand, nms_iou, lb, sw, sh, out);
}

// 256-entry table: f(dequantised value) for every 8-bit level of tensor o (int8 indexed q + 128, uint8 indexed q)
template <typename F>
static void level_lut(const NpuOut& o, F f, float* t) {
    for (int i = 0; i < 256; ++i) {
        const int q = o.type == NT_U8 ? i : i - 128;
        t[i] = f((q + o.zp) / o.scale);
    }
}
static inline int level(const void* p, const NpuOut& o, size_t i) {
    return o.type == NT_U8 ? int(static_cast<const uint8_t*>(p)[i]) : int(static_cast<const int8_t*>(p)[i]) + 128;
}

void yolox_decode(const void* reg, const NpuOut& rq, const void* obj, const NpuOut& oq, const void* cls,
                  const NpuOut& cq, int A, int N, int in_w, int in_h, float conf, float nms_iou,
                  const std::vector<char>& allowed, const Letterbox& lb, int sw, int sh, std::vector<Det>& out) {
    out.clear();
    auto sig = [](float x) { return 1.f / (1.f + std::exp(-x)); };
    float so[256], sc[256], ex[256], rv[256];
    level_lut(oq, sig, so);
    level_lut(cq, sig, sc);
    level_lut(rq, [](float x) { return std::exp(std::min(x, 20.f)); }, ex);
    level_lut(rq, [](float x) { return x; }, rv);
    const int g0w = in_w / 8, g0 = g0w * (in_h / 8), g1w = in_w / 16, g1 = g0 + g1w * (in_h / 16), g2w = in_w / 32;
    std::vector<Det> cand;
    for (int a = 0; a < A; ++a) {
        const float po = so[level(obj, oq, size_t(a))];
        if (po < conf) continue;  // score = obj * cls <= obj
        float best = -1;
        int bc = -1;
        for (int c = 0; c < N; ++c) {
            if (!allowed.empty() && !allowed[c]) continue;
            const float v = po * sc[level(cls, cq, size_t(c) * A + a)];
            if (v > best) { best = v; bc = c; }
        }
        if (bc < 0 || best < conf) continue;
        int gx, gy;
        float st;
        if (a < g0) { gx = a % g0w; gy = a / g0w; st = 8; }
        else if (a < g1) { gx = (a - g0) % g1w; gy = (a - g0) / g1w; st = 16; }
        else { gx = (a - g1) % g2w; gy = (a - g1) / g2w; st = 32; }
        const float cx = (rv[level(reg, rq, size_t(a))] + gx) * st, cy = (rv[level(reg, rq, size_t(A) + a)] + gy) * st;
        const float w = ex[level(reg, rq, size_t(2) * A + a)] * st, h = ex[level(reg, rq, size_t(3) * A + a)] * st;
        cand.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, bc});
    }
    nms_unletterbox(cand, nms_iou, lb, sw, sh, out);
}

}  // namespace aibox
