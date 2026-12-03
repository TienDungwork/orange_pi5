#include "plate.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../bytetrack.hpp"

namespace aibox {

const char kPlateChars[37] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

// vehicle_attr brand heads: the pi5 ALPR's car_attribute_v1 (30 brands) or server_aioc's attr_b0 (32 brands); told
// apart by the head size. Colors and seats are the same in both.
static const char* const kBrands30[30] = {"Audi", "BWM", "Bentley", "Ferrari", "Ford", "Honda", "Hyundai", "Infiniti",
                                          "Isuzu", "KIA", "LAND-ROVER", "Lamorghini", "Lexus", "MG", "Madaz", "Maybach",
                                          "Mescedes", "Mini Cooper", "Mitsubishi", "Nissan", "Peugeot", "Porsche",
                                          "Rolls-Royce", "Subaru", "Suzuki", "Toyota", "VinFast", "Volkswagen", "Volvo",
                                          "chevrolet"};  // the model's own spelling
static const char* const kBrands32[32] = {"Audi", "BMW", "Bentley", "Ferrari", "Ford", "Honda", "Hyundai", "Infiniti",
                                          "Isuzu", "KIA", "LAND-ROVER", "Lamborghini", "Lexus", "MG", "Maybach", "Mazda",
                                          "Mercedes", "Mini Cooper", "Mitsubishi", "Nissan", "Peugeot", "Porsche",
                                          "Rolls-Royce", "SRM", "Subaru", "Suzuki", "Thaco", "Toyota", "VinFast",
                                          "Volkswagen", "Volvo", "chevrolet"};  // brand_b0_last.pt class_names
static const char* const kColors[7] = {"blue", "dark", "golden", "green", "light", "red", "yellow"};
static const char* const kSeats[6] = {"16_seat", "29_seat", "40_seat", "5_seat", "7_seat", "9_seat"};

int plate_anchors(int in_w, int in_h, int levels) {
    int a = 0;
    for (int l = 0; l < levels; ++l) a += (in_h / (8 << l)) * (in_w / (8 << l));
    return a;
}

// box / cls tensors of a crop detector graph (2 outputs, 8-bit): box [B, reg, A] with reg 64 = DFL logits
// (side*16+bin) or reg 4 = YOLO26 raw l t r b in strides (no DFL), cls [B, nc, A] after sigmoid; strides 8/16 or
// 8/16/32. Returns the number of levels (0 = not such a graph).
static int det_outs(const NpuGraph& g, int in_w, int in_h, int nc, int& box, int& cls, int& reg) {
    if (g.outs.size() != 2) return 0;
    for (int levels : {2, 3}) {
        if (in_w % (4 << levels) || in_h % (4 << levels)) continue;
        const int A = plate_anchors(in_w, in_h, levels);
        for (int r : {64, 4}) {
            box = cls = -1;
            const size_t nb = size_t(g.batch) * size_t(r) * size_t(A), ncs = size_t(g.batch) * size_t(nc) * size_t(A);
            for (int k = 0; k < 2; ++k) {
                const NpuOut& o = g.outs[size_t(k)];
                if (o.type != NT_S8 && o.type != NT_U8) return 0;
                if (o.size == nb && box < 0 && (o.type == NT_S8 || r == 4)) box = k;
                else if (o.size == ncs && cls < 0) cls = k;
            }
            if (box >= 0 && cls >= 0) { reg = r; return levels; }
        }
    }
    return 0;
}

bool plate_det_load(ModelRt& m) {
    const auto& s = m.spec;
    if (!s.out_format.empty() && s.out_format != "yolo11_dfl_p34" && s.out_format != "yolo11_dfl_int8" &&
        s.out_format != "yolo26_det") {
        m.error = "unsupported output format " + s.out_format + " (yolo11_dfl_p34 | yolo11_dfl_int8 | yolo26_det)";
        return false;
    }
    if (s.in_w % 16 || s.in_h % 16) { m.error = "input size must be a multiple of 16"; return false; }
    if (s.files.empty()) { m.error = "no files"; return false; }
    const int nc = s.type == "plate_ocr" ? 36 : std::max(1, int(s.classes.size()));
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, nc, err, NpuKind::Yolo, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    for (auto& [b, g] : net->graphs()) {
        int bi, ci, reg;
        if (!det_outs(*g, s.in_w, s.in_h, nc, bi, ci, reg)) {
            m.error = "outputs of " + s.files.at(b) + " are not box 8-bit [" + std::to_string(b) + ", 64 | 4, A] + " +
                      "cls 8-bit [" + std::to_string(b) + ", " + std::to_string(nc) + ", A] (strides 8/16[/32])";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

void crop_det_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, int nc, float conf,
                     float nms_iou, std::vector<Det>& dets) {
    dets.clear();
    int bi, ci, reg;
    const int levels = det_outs(g, in_w, in_h, nc, bi, ci, reg);
    if (!levels) return;
    const int A = plate_anchors(in_w, in_h, levels);
    const NpuOut &bq = g.outs[size_t(bi)], &cq = g.outs[size_t(ci)];
    const uint8_t* base = static_cast<const uint8_t*>(out);
    const uint8_t* box = base + bq.offset + size_t(index) * size_t(reg) * size_t(A);
    const uint8_t* cls = base + cq.offset + size_t(index) * size_t(nc) * size_t(A);
    const bool cu8 = cq.type == NT_U8, bu8 = bq.type == NT_U8;
    auto q_at = [&](size_t i) { return cu8 ? int(cls[i]) : int(reinterpret_cast<const int8_t*>(cls)[i]); };
    auto b_at = [&](size_t i) { return bu8 ? int(box[i]) : int(reinterpret_cast<const int8_t*>(box)[i]); };
    // scores read at the centre of their 8-bit step (see yolo_dfl_decode)
    const int qthr = int(std::ceil(conf * cq.scale - cq.zp - 0.5f));
    float ex[256];
    for (int q = -128; q < 128; ++q) ex[q + 128] = std::exp(std::min(80.f, (float(q) + bq.zp) / bq.scale));
    int lvl_start[4] = {0, 0, 0, 0}, lvl_w[3] = {0, 0, 0};
    for (int l = 0, acc = 0; l < levels; ++l) {
        lvl_start[l] = acc;
        lvl_w[l] = in_w / (8 << l);
        acc += lvl_w[l] * (in_h / (8 << l));
        lvl_start[l + 1] = acc;
    }
    std::vector<Det> cand;
    for (int a = 0; a < A; ++a) {
        int best = INT32_MIN, bc = -1;
        for (int c = 0; c < nc; ++c) {  // strict >: the lower class index wins a tie (as rk_engine.cpp)
            const int q = q_at(size_t(c) * size_t(A) + size_t(a));
            if (q > best) { best = q; bc = c; }
        }
        if (bc < 0 || best < qthr) continue;
        int l = 0;
        while (l + 1 < levels && a >= lvl_start[l + 1]) ++l;
        const int off = a - lvl_start[l], gx = off % lvl_w[l], gy = off / lvl_w[l];
        const float st = float(8 << l);
        float d[4];
        for (int k = 0; k < 4; ++k) {
            if (reg == 4) {  // YOLO26: the distance itself
                d[k] = (float(b_at(size_t(k) * size_t(A) + size_t(a))) + bq.zp) / bq.scale;
                continue;
            }
            float sum = 0, acc = 0;
            for (int j = 0; j < 16; ++j) {
                const float e = ex[b_at(size_t(k * 16 + j) * size_t(A) + size_t(a)) + 128];
                sum += e;
                acc += e * float(j);
            }
            d[k] = sum > 0 ? acc / sum : 0.f;
        }
        const float cx = (float(gx) + 0.5f) * st, cy = (float(gy) + 0.5f) * st;
        cand.push_back({cx - d[0] * st, cy - d[1] * st, cx + d[2] * st, cy + d[3] * st,
                        (float(best) + cq.zp + 0.5f) / cq.scale, bc});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Det& x, const Det& y) { return x.score > y.score; });
    std::vector<char> dead(cand.size(), 0);
    for (size_t i = 0; i < cand.size() && dets.size() < 300; ++i) {
        if (dead[i]) continue;
        const Det& p = cand[i];
        for (size_t j = i + 1; j < cand.size(); ++j)
            if (!dead[j] && cand[j].cls == p.cls &&
                bt::iou_xyxy({p.x1, p.y1, p.x2, p.y2}, {cand[j].x1, cand[j].y1, cand[j].x2, cand[j].y2}) > nms_iou)
                dead[j] = 1;
        dets.push_back(p);
    }
}

void plate_graph_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, int nc, float conf,
                        float nms_iou, std::vector<Det>& dets) {
    crop_det_decode(g, out, index, in_w, in_h, nc, conf, nms_iou, dets);
}

// server_aioc business/plate/rules.cpp isPlateValid: one of the 10 Vietnamese layouts (N digit, C letter) and the
// 2-char prefix rule: two digits must not be a DIGIT_CAR code, two letters must be an ALPHA_ARMY code.
bool plate_is_good(const std::string& t) {
    static const char* const styles[] = {"NNCNNNNN", "NNCNNNNNN", "CCNNNN",    "NNCNNNN",   "NNCCNNNN",
                                         "NNNNNCC",  "NNNNNCN",   "NNNNNCCNN", "NNCCNNNNN", "NNCCNNNNNN"};
    static const char* const digit_car[] = {"00", "01", "02", "03", "04", "05", "06", "07", "08",
                                            "09", "10", "44", "45", "46", "87", "91", "96"};
    static const char* const alpha_army[] = {
        "AA", "AB", "AC", "AD", "AM", "AN", "AT", "AV", "BB", "BC", "BH", "BK", "BL", "BP", "BT", "CA", "CB", "CC", "CD",
        "CH", "CM", "CN", "CP", "CT", "CV", "HA", "HB", "HC", "HD", "HE", "HH", "HN", "HQ", "HT", "KA", "KB", "KC", "KD",
        "KK", "KP", "KT", "KV", "PA", "PG", "PK", "PM", "PQ", "PX", "QA", "QB", "QC", "QH", "QM", "TA", "TC", "TH", "TK",
        "TM", "TN", "TT", "VT"};
    bool style = false;
    for (const char* st : styles) {
        const size_t n = std::char_traits<char>::length(st);
        if (t.size() != n) continue;
        bool ok = true;
        for (size_t i = 0; i < n && ok; ++i)
            ok = st[i] == 'N' ? std::isdigit((unsigned char)t[i]) != 0 : std::isalpha((unsigned char)t[i]) != 0;
        if (ok) { style = true; break; }
    }
    if (!style) return false;
    const std::string p = t.substr(0, 2);
    auto in = [&](const char* const* set, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (p == set[i]) return true;
        return false;
    };
    const bool d0 = std::isdigit((unsigned char)t[0]) != 0, d1 = std::isdigit((unsigned char)t[1]) != 0;
    if (d0 && d1) return !in(digit_car, sizeof digit_car / sizeof *digit_car);
    if (!d0 && !d1) return in(alpha_army, sizeof alpha_army / sizeof *alpha_army);
    return true;
}

// server_aioc probes/char_assembler.cpp: conf-descending greedy dedup (IoU > 0.40), a least-squares line through the
// character centres, two rows when the residual spread exceeds 0.5 x the mean character height (top row = residual
// <= the middle of the spread), each row stable-sorted by centre x. No validation here (plate_is_good -> good).
PlateText plate_assemble(const std::vector<Det>& in) {
    static constexpr float kIouDedup = 0.40f;
    static constexpr double kSquareRatio = 0.50;
    PlateText r;
    std::vector<Det> boxes(in);
    std::stable_sort(boxes.begin(), boxes.end(), [](const Det& a, const Det& b) { return a.score > b.score; });
    std::vector<Det> kept;
    for (const Det& c : boxes) {
        bool dup = false;
        for (const Det& k : kept)
            if (bt::iou_xyxy({c.x1, c.y1, c.x2, c.y2}, {k.x1, k.y1, k.x2, k.y2}) > kIouDedup) { dup = true; break; }
        if (!dup && c.cls >= 0 && c.cls < 36) kept.push_back(c);
    }
    const size_t n = kept.size();
    if (n == 0) return r;
    auto cx = [&](size_t i) { return 0.5 * (double(kept[i].x1) + double(kept[i].x2)); };
    auto cy = [&](size_t i) { return 0.5 * (double(kept[i].y1) + double(kept[i].y2)); };
    std::vector<size_t> top, bot;
    if (n == 1) {
        top.push_back(0);
    } else {
        double sh = 0, sx = 0, sy = 0;
        for (size_t i = 0; i < n; ++i) { sh += double(kept[i].y2 - kept[i].y1); sx += cx(i); sy += cy(i); }
        const double avg_h = sh / double(n), mx = sx / double(n), my = sy / double(n);
        double cov = 0, var = 0;
        for (size_t i = 0; i < n; ++i) { cov += (cx(i) - mx) * (cy(i) - my); var += (cx(i) - mx) * (cx(i) - mx); }
        const double slope = var > 1e-6 ? cov / var : 0.0, icpt = my - slope * mx;
        std::vector<double> res(n);
        for (size_t i = 0; i < n; ++i) res[i] = cy(i) - (slope * cx(i) + icpt);
        const auto [rmin, rmax] = std::minmax_element(res.begin(), res.end());
        r.two_line = avg_h > 0 && (*rmax - *rmin) / avg_h > kSquareRatio;
        const double split = 0.5 * (*rmin + *rmax);
        for (size_t i = 0; i < n; ++i) (r.two_line && res[i] > split ? bot : top).push_back(i);
    }
    auto by_x = [&](size_t a, size_t b) { return cx(a) < cx(b); };
    std::stable_sort(top.begin(), top.end(), by_x);
    std::stable_sort(bot.begin(), bot.end(), by_x);
    float sc = 0;
    for (auto* row : {&top, &bot})
        for (size_t i : *row) {
            const char c = kPlateChars[kept[i].cls];
            r.text.push_back(c);
            r.chars.push_back({c, kept[i].score});
            sc += kept[i].score;
        }
    r.char_conf = sc / float(n);
    r.good = plate_is_good(r.text);
    return r;
}

// server_aioc business/attribute/plate_color.cpp (Vietnamese plates: white / yellow with dark text, blue / red with
// white text): 10 % border cut, Otsu on luma (77R + 150G + 29B) >> 8, the larger class is the background; no
// contrast (< 40 luma) -> the mean HSV alone. "" = unknown.
const char* plate_color(const uint8_t* rgb, int w, int h, int stride) {
    struct Hsv { double h = 0, s = 0, v = 0; };
    struct Sum {
        double r = 0, g = 0, b = 0, luma = 0;
        size_t n = 0;
        double mean_luma() const { return n ? luma / double(n) : 0.0; }
        Hsv hsv() const {
            Hsv o;
            if (!n) return o;
            const double k = 1.0 / (255.0 * double(n)), rr = r * k, gg = g * k, bb = b * k;
            const double mx = std::max({rr, gg, bb}), mn = std::min({rr, gg, bb}), d = mx - mn;
            o.v = mx;
            o.s = mx <= 0 ? 0 : d / mx;
            if (d <= 0) return o;
            o.h = mx == rr ? 60.0 * ((gg - bb) / d) : mx == gg ? 60.0 * ((bb - rr) / d + 2.0) : 60.0 * ((rr - gg) / d + 4.0);
            if (o.h < 0) o.h += 360.0;
            return o;
        }
    };
    auto yellow = [](const Hsv& c) { return c.s >= 0.35 && c.h >= 25.0 && c.h <= 70.0; };
    auto red = [](const Hsv& c) { return c.s >= 0.40 && (c.h <= 20.0 || c.h >= 330.0); };
    auto blue = [](const Hsv& c) { return c.s >= 0.30 && c.h >= 180.0 && c.h <= 260.0; };
    auto dark_text = [&](const Hsv& bg) -> const char* { return bg.v < 0.35 ? "" : yellow(bg) ? "YELLOW" : "WHITE"; };
    if (!rgb || w < 8 || h < 8 || stride < w * 3) return "";
    const int x0 = int(w * 0.10), y0 = int(h * 0.10), x1 = w - x0, y1 = h - y0;
    auto luma = [](const uint8_t* p) { return (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8; };
    uint32_t hist[256] = {};
    size_t total = 0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* p = rgb + size_t(y) * size_t(stride) + size_t(x0) * 3;
        for (int x = x0; x < x1; ++x, p += 3) ++hist[luma(p)];
        total += size_t(x1 - x0);
    }
    if (!total) return "";
    double sum_all = 0, sum_bg = 0, w_bg = 0, best_var = -1;
    int thr = 127;
    for (int t = 0; t < 256; ++t) sum_all += double(t) * hist[t];
    for (int t = 0; t < 256; ++t) {
        w_bg += hist[t];
        if (w_bg == 0) continue;
        const double w_fg = double(total) - w_bg;
        if (w_fg == 0) break;
        sum_bg += double(t) * hist[t];
        const double diff = sum_bg / w_bg - (sum_all - sum_bg) / w_fg, var = w_bg * w_fg * diff * diff;
        if (var > best_var) { best_var = var; thr = t; }
    }
    Sum dark, bright;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* p = rgb + size_t(y) * size_t(stride) + size_t(x0) * 3;
        for (int x = x0; x < x1; ++x, p += 3) {
            const int l = luma(p);
            Sum& s = l > thr ? bright : dark;
            s.r += p[0]; s.g += p[1]; s.b += p[2]; s.luma += l; ++s.n;
        }
    }
    if (bright.mean_luma() - dark.mean_luma() < 40.0) {
        Sum all = bright;
        all.r += dark.r; all.g += dark.g; all.b += dark.b; all.luma += dark.luma; all.n += dark.n;
        const Hsv c = all.hsv();
        if (yellow(c)) return "YELLOW";
        if (red(c)) return "RED";
        if (blue(c)) return "BLUE";
        if (c.s < 0.25 && c.v >= 0.35) return "WHITE";
        return "";
    }
    if (bright.n >= dark.n) return dark_text(bright.hsv());
    const Hsv bg = dark.hsv();
    if (red(bg)) return "RED";
    if (blue(bg)) return "BLUE";
    if (bg.v >= 0.40) return dark_text(bright.hsv());  // blurred light plate: Otsu split it into shade + light
    return "";
}

// type classify (one softmax head, e.g. server_aioc's bad_good_bike_b0): logits of one item -> best class index and
// its probability; false when the graph has no such output
bool classify_load(ModelRt& m) {
    const auto& s = m.spec;
    if (s.files.empty()) { m.error = "no files"; return false; }
    if (s.classes.empty()) { m.error = "classify needs classes"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, int(s.classes.size()), err, NpuKind::Embedding, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    for (auto& [b, g] : net->graphs()) {
        if (g->outs.size() != 1 ||
            g->outs[0].size / size_t(std::max(1, npu_type_bytes(g->outs[0].type))) / size_t(b) != s.classes.size()) {
            m.error = "output of " + s.files.at(b) + " is not one [" + std::to_string(b) + ", " +
                      std::to_string(s.classes.size()) + "] logits tensor";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

bool vehicle_attr_load(ModelRt& m) {
    const auto& s = m.spec;
    if (s.files.empty()) { m.error = "no files"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, 43, err, NpuKind::Embedding, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    for (auto& [b, g] : net->graphs()) {
        std::vector<size_t> n;
        for (auto& o : g->outs) n.push_back(o.size / std::max(1, npu_type_bytes(o.type)) / size_t(b));
        std::sort(n.begin(), n.end());
        if (n != std::vector<size_t>{6, 7, 30} && n != std::vector<size_t>{6, 7, 32}) {
            m.error = "outputs of " + s.files.at(b) + " are not the brand (30 | 32) / color (7) / seat (6) logits";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

static float deq(const NpuOut& o, const uint8_t* p, size_t i) {
    switch (o.type) {
        case NT_S8: return (reinterpret_cast<const int8_t*>(p)[i] + o.zp) / o.scale;
        case NT_U8: return (p[i] + o.zp) / o.scale;
        case NT_S16: return (reinterpret_cast<const int16_t*>(p)[i] + o.zp) / o.scale;
        case NT_U16: return (reinterpret_cast<const uint16_t*>(p)[i] + o.zp) / o.scale;
        case NT_F32: return reinterpret_cast<const float*>(p)[i];
        default: return 0.f;
    }
}

// one head's logits (30 | 32 brand / 7 color / 6 seat, told apart by size) -> softmax, argmax into r
static void vehicle_attr_head(std::vector<float> v, json& r) {
    const size_t n = v.size();
    const char* const* names = n == 30 ? kBrands30 : n == 32 ? kBrands32 : n == 7 ? kColors : n == 6 ? kSeats : nullptr;
    const char* key = n == 30 || n == 32 ? "brand" : n == 7 ? "color" : "seat";
    if (!names) return;
    const float mx = *std::max_element(v.begin(), v.end());
    float sum = 0;
    for (float& x : v) sum += (x = std::exp(x - mx));
    const size_t best = size_t(std::max_element(v.begin(), v.end()) - v.begin());
    r[key] = names[best];
    r[std::string(key) + "_conf"] = r4(v[best] / sum);
}

json vehicle_attr_decode(const NpuGraph& g, const void* out, int index) {
    json r = json::object();
    const uint8_t* base = static_cast<const uint8_t*>(out);
    for (const NpuOut& o : g.outs) {
        const size_t n = o.size / std::max(1, npu_type_bytes(o.type)) / size_t(g.batch);
        if (n != 30 && n != 32 && n != 7 && n != 6) continue;
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = deq(o, base + o.offset, size_t(index) * n + i);
        vehicle_attr_head(std::move(v), r);
    }
    return r;
}

json vehicle_attr_decode(const std::vector<std::vector<float>>& logits) {
    json r = json::object();
    for (const auto& v : logits) vehicle_attr_head(v, r);
    return r;
}

bool vehicle_attr_check_outputs(const std::vector<size_t>& sizes, std::string& err) {
    std::vector<size_t> n = sizes;
    std::sort(n.begin(), n.end());
    if (n == std::vector<size_t>{6, 7, 30} || n == std::vector<size_t>{6, 7, 32}) return true;
    err = "outputs are not the brand (30 | 32) / color (7) / seat (6) logits";
    return false;
}

int classify_decode(const NpuGraph& g, const void* out, int index, int nc, float& prob) {
    prob = 0.f;
    if (g.outs.size() != 1 || nc <= 0) return -1;
    const NpuOut& o = g.outs[0];
    const uint8_t* base = static_cast<const uint8_t*>(out) + o.offset;
    std::vector<float> v(static_cast<size_t>(nc));
    for (int i = 0; i < nc; ++i) v[size_t(i)] = deq(o, base, size_t(index) * size_t(nc) + size_t(i));
    const float mx = *std::max_element(v.begin(), v.end());
    float sum = 0;
    for (float& x : v) sum += (x = std::exp(x - mx));
    const int best = int(std::max_element(v.begin(), v.end()) - v.begin());
    prob = sum > 0 ? v[size_t(best)] / sum : 0.f;
    return best;
}

// ------------------------------------------------------------------ plate_kpt (pi5 ALPR rk_infer_pose)
// Element count of output k (all frames).
static size_t out_elems(const NpuGraph& g, size_t k) {
    const NpuOut& o = g.outs[k];
    const int tb = npu_type_bytes(o.type);
    return tb > 0 ? o.size / size_t(tb) : 0;
}

// 9 outputs in rk_engine.cpp's order: branch b (stride 8 << b) = outputs 3b (box 64 ch), 3b+1 (conf 1 ch),
// 3b+2 (kpt nk ch, nk a multiple of 3, >= 12). nk = keypoint values per cell.
static bool kpt_outs(const NpuGraph& g, int in_w, int in_h, int& nk) {
    nk = 0;
    if (g.outs.size() != 9) return false;
    for (int b = 0; b < 3; ++b) {
        const int s = 8 << b;
        if (in_w % s || in_h % s) return false;
        const size_t hw = size_t(in_w / s) * size_t(in_h / s) * size_t(g.batch);
        const size_t nb = out_elems(g, size_t(3 * b)), nc = out_elems(g, size_t(3 * b + 1)), nkp = out_elems(g, size_t(3 * b + 2));
        if (nb != 64 * hw || nc != hw || nkp == 0 || nkp % hw) return false;
        const int k = int(nkp / hw);
        if (k < 12 || k % 3 || (nk && k != nk)) return false;
        nk = k;
    }
    return true;
}

bool plate_kpt_load(ModelRt& m) {
    const auto& s = m.spec;
    if (!s.out_format.empty() && s.out_format != "yolo11_pose_kpt4") {
        m.error = "unsupported output format " + s.out_format + " (plate_kpt: yolo11_pose_kpt4)";
        return false;
    }
    if (s.in_w % 32 || s.in_h % 32) { m.error = "input size must be a multiple of 32"; return false; }
    if (s.files.empty()) { m.error = "no files"; return false; }
    std::string err;
    auto net = NpuNet::load(s.files, s.in_w, s.in_h, 12, err, NpuKind::Pose, opts().crop_ctx());
    if (!net) { m.error = err; return false; }
    for (auto& [b, g] : net->graphs()) {
        int nk;
        if (!kpt_outs(*g, s.in_w, s.in_h, nk)) {
            m.error = "outputs of " + s.files.at(b) + " are not 3 x [box 64, conf 1, kpt 12] (strides 8/16/32, " +
                      "yolo11-pose with split heads)";
            return false;
        }
    }
    m.net = std::move(net);
    return true;
}

bool plate_kpt_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, const float* roi,
                      KptPlate& p) {
    int nk;
    if (!kpt_outs(g, in_w, in_h, nk)) return false;
    const uint8_t* base = static_cast<const uint8_t*>(out);
    float best = -1e30f;
    int bb = -1, boff = 0, bgx = 0, bgy = 0;
    for (int b = 0; b < 3; ++b) {
        const int s = 8 << b, gw = in_w / s, gh = in_h / s, hw = gw * gh;
        const NpuOut& co = g.outs[size_t(3 * b + 1)];
        const size_t c0 = size_t(index) * size_t(hw);
        for (int off = 0; off < hw; ++off) {
            if (roi) {  // the cell centre (letterboxed input pixels) must lie in the ROI
                const float cx = (off % gw + 0.5f) * float(s), cy = (off / gw + 0.5f) * float(s);
                if (cx < roi[0] || cx > roi[2] || cy < roi[1] || cy > roi[3]) continue;
            }
            const float v = deq(co, base + co.offset, c0 + size_t(off));
            if (v > best) { best = v; bb = b; boff = off; bgx = off % gw; bgy = off / gw; }
        }
    }
    if (bb < 0) return false;
    const int s = 8 << bb, hw = (in_w / s) * (in_h / s);
    const NpuOut& ko = g.outs[size_t(3 * bb + 2)];
    const uint8_t* kp = base + ko.offset;
    const size_t k0 = size_t(index) * size_t(nk) * size_t(hw);
    for (int j = 0; j < 12; j += 3) {
        const float rx = deq(ko, kp, k0 + size_t(j) * hw + boff);
        const float ry = deq(ko, kp, k0 + size_t(j + 1) * hw + boff);
        const float rv = deq(ko, kp, k0 + size_t(j + 2) * hw + boff);
        p.k[j] = (rx * 2.f + float(bgx)) * float(s);
        p.k[j + 1] = (ry * 2.f + float(bgy)) * float(s);
        p.k[j + 2] = 1.f / (1.f + std::exp(-rv));
    }
    p.conf = best;
    return true;
}

bool plate_kpt_locate(const NpuGraph& g, const void* out, int index, int in_w, int in_h, const Letterbox& lb, int iw,
                      int ih, float conf_thr, float vis_thr, bool roi, KptLocated& r) {
    static constexpr float kRoiX0 = 0.15f, kRoiX1 = 0.85f, kRoiY0 = 0.35f, kRoiY1 = 1.0f, kRoiMargin = 0.02f;
    static constexpr int kMaxW = 1024, kMaxH = 384;
    r = KptLocated{};
    const float W = float(iw), H = float(ih);
    const float rx0 = std::max(kRoiX0, kRoiMargin) * W, rx1 = std::min(kRoiX1, 1.f - kRoiMargin) * W;
    const float ry0 = std::max(kRoiY0, kRoiMargin) * H, ry1 = std::min(kRoiY1, 1.f - kRoiMargin) * H;
    const float nroi[4] = {rx0 * lb.s + lb.px, ry0 * lb.s + lb.py, rx1 * lb.s + lb.px, ry1 * lb.s + lb.py};
    KptPlate p;
    if (!plate_kpt_decode(g, out, index, in_w, in_h, roi ? nroi : nullptr, p) || p.conf < conf_thr) return false;
    float k[12];  // corners in crop pixels
    for (int j = 0; j < 12; j += 3) {
        k[j] = (p.k[j] - lb.px) / lb.s;
        k[j + 1] = (p.k[j + 1] - lb.py) / lb.s;
        k[j + 2] = p.k[j + 2];
    }
    float fx1 = 1e30f, fy1 = 1e30f, fx2 = -1e30f, fy2 = -1e30f, vmin = 1.f;
    for (int j = 0; j < 12; j += 3) {
        fx1 = std::min(fx1, k[j]); fx2 = std::max(fx2, k[j]);
        fy1 = std::min(fy1, k[j + 1]); fy2 = std::max(fy2, k[j + 1]);
        vmin = std::min(vmin, k[j + 2]);
    }
    if (roi) {  // the decoded plate (not just its cell) inside the ROI, clear of the crop border
        const float cx = (k[0] + k[3] + k[6] + k[9]) / 4.f, cy = (k[1] + k[4] + k[7] + k[10]) / 4.f;
        if (cx < rx0 || cx > rx1 || cy < ry0 || cy > ry1) return false;
        if (fx1 <= 1.f || fy1 <= 1.f || fx2 >= W - 1.f || fy2 >= H - 1.f) return false;
    }
    r.conf = p.conf;
    r.vmin = vmin;
    r.x1 = std::max(0, int(fx1)); r.y1 = std::max(0, int(fy1));
    r.x2 = std::min(iw, int(fx2)); r.y2 = std::min(ih, int(fy2));
    float q[8] = {k[0], k[1], k[3], k[4], k[6], k[7], k[9], k[10]};
    // server_aioc plate warp: 3 corners with visibility >= vis_thr suffice, the 4th completes the parallelogram
    // (missing = its two neighbours - the opposite corner)
    int nvis = 0, miss = -1;
    for (int c = 0; c < 4; ++c) {
        if (k[3 * c + 2] >= vis_thr) ++nvis;
        else miss = c;
    }
    if (nvis == 3) {
        const int a = (miss + 3) % 4, o = (miss + 2) % 4, b = (miss + 1) % 4;
        q[2 * miss] = q[2 * a] + q[2 * b] - q[2 * o];
        q[2 * miss + 1] = q[2 * a + 1] + q[2 * b + 1] - q[2 * o + 1];
    }
    std::copy(q, q + 8, r.q);
    if (nvis >= 3) {
        auto len = [](float ax, float ay, float bx, float by) { return std::hypot(ax - bx, ay - by); };
        r.w = std::min(int(std::max(len(q[0], q[1], q[2], q[3]), len(q[6], q[7], q[4], q[5]))), kMaxW);
        r.h = std::min(int(std::max(len(q[0], q[1], q[6], q[7]), len(q[2], q[3], q[4], q[5]))), kMaxH);
        r.warp = r.w >= 10 && r.h >= 6;
    }
    return true;
}

// 3x3 homography (h[8] = 1) mapping the 4 points src onto dst: an 8x8 system, Gauss-Jordan with partial pivoting
static bool persp_matrix(const double src[8], const double dst[8], double h[8]) {
    double a[8][9];
    for (int i = 0; i < 4; ++i) {
        const double u = src[2 * i], v = src[2 * i + 1], x = dst[2 * i], y = dst[2 * i + 1];
        const double r0[9] = {u, v, 1, 0, 0, 0, -u * x, -v * x, x};
        const double r1[9] = {0, 0, 0, u, v, 1, -u * y, -v * y, y};
        for (int j = 0; j < 9; ++j) { a[2 * i][j] = r0[j]; a[2 * i + 1][j] = r1[j]; }
    }
    for (int c = 0; c < 8; ++c) {
        int p = c;
        for (int r = c + 1; r < 8; ++r) if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        if (std::fabs(a[p][c]) < 1e-12) return false;
        if (p != c) for (int j = 0; j < 9; ++j) std::swap(a[p][j], a[c][j]);
        for (int r = 0; r < 8; ++r) {
            if (r == c) continue;
            const double f = a[r][c] / a[c][c];
            for (int j = c; j < 9; ++j) a[r][j] -= f * a[c][j];
        }
    }
    for (int i = 0; i < 8; ++i) h[i] = a[i][8] / a[i][i];
    return true;
}

bool warp_quad_rgb(const uint8_t* src, int sw, int sh, const float q[8], int w, int h, std::vector<uint8_t>& dst) {
    dst.assign(size_t(w) * size_t(h) * 3, 0);
    if (w <= 0 || h <= 0 || sw <= 0 || sh <= 0) return false;
    // output pixel (u, v) <- source point M (u, v): the output corners are the quad's corners
    const double s[8] = {0, 0, double(w - 1), 0, double(w - 1), double(h - 1), 0, double(h - 1)};
    double d[8], m[8];
    for (int i = 0; i < 8; ++i) d[i] = q[i];
    if (!persp_matrix(s, d, m)) return false;
    const int W1 = sw - 1, H1 = sh - 1;
    const size_t st = size_t(sw) * 3;
    uint8_t* out = dst.data();
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            const double den = m[6] * u + m[7] * v + 1.0;
            double xr = (m[0] * u + m[1] * v + m[2]) / den, yr = (m[3] * u + m[4] * v + m[5]) / den;
            if (!std::isfinite(xr) || !std::isfinite(yr)) xr = yr = 0;  // point at infinity (folded quad)
            const double x = std::clamp(xr, 0.0, double(W1)), y = std::clamp(yr, 0.0, double(H1));
            const int x0 = int(x), y0 = int(y), x1 = std::min(x0 + 1, W1), y1 = std::min(y0 + 1, H1);
            const double fx = x - x0, fy = y - y0;
            const uint8_t *p00 = src + size_t(y0) * st + size_t(x0) * 3, *p01 = src + size_t(y0) * st + size_t(x1) * 3;
            const uint8_t *p10 = src + size_t(y1) * st + size_t(x0) * 3, *p11 = src + size_t(y1) * st + size_t(x1) * 3;
            uint8_t* o = out + (size_t(v) * w + u) * 3;
            for (int c = 0; c < 3; ++c) {
                const double t = (p00[c] * (1 - fx) + p01[c] * fx) * (1 - fy) + (p10[c] * (1 - fx) + p11[c] * fx) * fy;
                o[c] = uint8_t(std::lround(t));
            }
        }
    return true;
}

}  // namespace aibox
