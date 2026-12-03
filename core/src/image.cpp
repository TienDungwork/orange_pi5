#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "util.hpp"

#ifdef AIBOX_HAVE_TURBOJPEG
#include <turbojpeg.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include <stb_image_write.h>
#define STB_TRUETYPE_IMPLEMENTATION
#include <stb_truetype.h>

namespace aibox {

static bool sane_dims(int w, int h) { return w > 0 && h > 0 && w <= MAX_IMAGE_SIDE && h <= MAX_IMAGE_SIDE; }

Image::Image(int w_, int h_, Rgb fill)
    : w(sane_dims(w_, h_) ? w_ : 0),
      h(sane_dims(w_, h_) ? h_ : 0),
      px(static_cast<size_t>(w) * static_cast<size_t>(h) * 3) {
    for (size_t i = 0; i < px.size(); i += 3) {
        px[i] = fill.r;
        px[i + 1] = fill.g;
        px[i + 2] = fill.b;
    }
}

// ------------------------------------------------------------------ JPEG
const char* jpeg_backend() {
#ifdef AIBOX_HAVE_TURBOJPEG
    return "turbojpeg";
#else
    return "stb";
#endif
}

bool jpeg_decode(const std::string& data, Image& out) {
    if (data.size() < 4) return false;
#ifdef AIBOX_HAVE_TURBOJPEG
    tjhandle tj = tjInitDecompress();
    if (tj) {
        int w = 0, h = 0, sub = 0, cs = 0;
        auto* src = reinterpret_cast<unsigned char*>(const_cast<char*>(data.data()));
        if (tjDecompressHeader3(tj, src, static_cast<unsigned long>(data.size()), &w, &h, &sub, &cs) == 0 &&
            sane_dims(w, h)) {
            out.w = w;
            out.h = h;
            out.px.assign(static_cast<size_t>(w) * h * 3, 0);
            int rc = tjDecompress2(tj, src, static_cast<unsigned long>(data.size()), out.px.data(), w, 0, h, TJPF_RGB, 0);
            tjDestroy(tj);
            return rc == 0;
        }
        tjDestroy(tj);
        return false;  // with libturbojpeg, a JPEG it cannot read is refused (no second, less hardened decoder)
    }
#endif
    int w = 0, h = 0, n = 0;
    unsigned char* p = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(data.data()), static_cast<int>(data.size()),
                                             &w, &h, &n, 3);
    if (!p) return false;
    if (!sane_dims(w, h)) {
        stbi_image_free(p);
        return false;
    }
    out.w = w;
    out.h = h;
    out.px.assign(p, p + static_cast<size_t>(w) * h * 3);
    stbi_image_free(p);
    return true;
}

static void stb_write_cb(void* ctx, void* data, int size) {
    static_cast<std::string*>(ctx)->append(static_cast<const char*>(data), static_cast<size_t>(size));
}

std::string jpeg_encode(const Image& img, int quality) {
    std::string out;
    if (img.empty()) return out;
#ifdef AIBOX_HAVE_TURBOJPEG
    tjhandle tj = tjInitCompress();
    if (tj) {
        unsigned char* buf = nullptr;
        unsigned long size = 0;
        int rc = tjCompress2(tj, img.px.data(), img.w, 0, img.h, TJPF_RGB, &buf, &size, TJSAMP_420, quality, 0);
        if (rc == 0) out.assign(reinterpret_cast<char*>(buf), size);
        if (buf) tjFree(buf);
        tjDestroy(tj);
        if (rc == 0) return out;
        out.clear();
    }
#endif
    stbi_write_jpg_to_func(stb_write_cb, &out, img.w, img.h, 3, img.px.data(), quality);
    return out;
}

// ------------------------------------------------------------------ geometry ops
Image crop(const Image& img, int x0, int y0, int x1, int y1) {
    x0 = std::max(0, std::min(x0, img.w));
    x1 = std::max(x0, std::min(x1, img.w));
    y0 = std::max(0, std::min(y0, img.h));
    y1 = std::max(y0, std::min(y1, img.h));
    if (x1 <= x0 || y1 <= y0) return Image();  // empty: img.at(x0, y) would point past the pixels
    Image out(x1 - x0, y1 - y0);
    for (int y = y0; y < y1; ++y)
        std::memcpy(out.at(0, y - y0), img.at(x0, y), static_cast<size_t>(x1 - x0) * 3);
    return out;
}

struct Taps {
    std::vector<int> start, count;
    std::vector<float> w;  // count per output, packed
    std::vector<size_t> off;
};

static Taps make_taps(int in, int out) {
    Taps t;
    double scale = static_cast<double>(in) / out;
    double support = scale > 1.0 ? scale : 1.0;  // triangle kernel, widened when shrinking (antialiasing)
    for (int i = 0; i < out; ++i) {
        double center = (i + 0.5) * scale;
        int j0 = std::max(0, static_cast<int>(std::floor(center - support)));
        int j1 = std::min(in - 1, static_cast<int>(std::ceil(center + support)));
        t.off.push_back(t.w.size());
        t.start.push_back(j0);
        double sum = 0;
        size_t first = t.w.size();
        for (int j = j0; j <= j1; ++j) {
            double x = std::fabs((j + 0.5 - center) / support);
            double wt = x < 1.0 ? 1.0 - x : 0.0;
            t.w.push_back(static_cast<float>(wt));
            sum += wt;
        }
        int cnt = j1 - j0 + 1;
        if (sum <= 0) {  // degenerate: nearest
            for (int k = 0; k < cnt; ++k) t.w[first + k] = 0;
            int nj = std::min(in - 1, std::max(0, static_cast<int>(center)));
            t.w[first + (nj - j0)] = 1.0f;
            sum = 1;
        }
        for (int k = 0; k < cnt; ++k) t.w[first + k] = static_cast<float>(t.w[first + k] / sum);
        t.count.push_back(cnt);
    }
    return t;
}

Image resize(const Image& img, int nw, int nh) {
    if (img.empty() || nw <= 0 || nh <= 0) return Image();
    if (nw == img.w && nh == img.h) return img;
    Taps tx = make_taps(img.w, nw), ty = make_taps(img.h, nh);
    std::vector<float> tmp(static_cast<size_t>(nw) * img.h * 3);
    for (int y = 0; y < img.h; ++y) {
        const uint8_t* row = img.at(0, y);
        float* trow = &tmp[static_cast<size_t>(y) * nw * 3];
        for (int x = 0; x < nw; ++x) {
            float r = 0, g = 0, b = 0;
            const float* w = &tx.w[tx.off[x]];
            const uint8_t* p = row + static_cast<size_t>(tx.start[x]) * 3;
            for (int k = 0; k < tx.count[x]; ++k, p += 3) {
                r += w[k] * p[0];
                g += w[k] * p[1];
                b += w[k] * p[2];
            }
            size_t o = static_cast<size_t>(x) * 3;
            trow[o] = r;
            trow[o + 1] = g;
            trow[o + 2] = b;
        }
    }
    Image out(nw, nh);
    for (int y = 0; y < nh; ++y) {
        const float* w = &ty.w[ty.off[y]];
        uint8_t* orow = out.at(0, y);
        for (int x = 0; x < nw; ++x) {
            float acc[3] = {0, 0, 0};
            for (int k = 0; k < ty.count[y]; ++k) {
                const float* p = &tmp[(static_cast<size_t>(ty.start[y] + k) * nw + x) * 3];
                acc[0] += w[k] * p[0];
                acc[1] += w[k] * p[1];
                acc[2] += w[k] * p[2];
            }
            for (int c = 0; c < 3; ++c)
                orow[x * 3 + c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(acc[c]))));
        }
    }
    return out;
}

std::pair<int, int> thumbnail_size(int w, int h, int max_w, int max_h) {
    // PIL 10: preserve_aspect_ratio() + round_aspect()
    if (max_w >= w && max_h >= h) return {w, h};
    double aspect = static_cast<double>(w) / h;
    int x = max_w, y = max_h;
    if (static_cast<double>(x) / y >= aspect) {
        double n = y * aspect;
        double f = std::floor(n), c = std::ceil(n);
        auto key = [&](double v) { return std::fabs(aspect - v / y); };
        x = static_cast<int>(std::max(key(f) <= key(c) ? f : c, 1.0));
    } else {
        double n = x / aspect;
        double f = std::floor(n), c = std::ceil(n);
        auto key = [&](double v) { return v == 0 ? 0.0 : std::fabs(aspect - x / v); };
        y = static_cast<int>(std::max(key(f) <= key(c) ? f : c, 1.0));
    }
    return {x, y};
}

// ------------------------------------------------------------------ drawing
static inline void put(Image& img, int x, int y, Rgb c) {
    if (x < 0 || y < 0 || x >= img.w || y >= img.h) return;
    uint8_t* p = img.at(x, y);
    p[0] = c.r;
    p[1] = c.g;
    p[2] = c.b;
}

static inline void blend(Image& img, int x, int y, Rgb c, int a) {
    if (x < 0 || y < 0 || x >= img.w || y >= img.h || a <= 0) return;
    uint8_t* p = img.at(x, y);
    if (a >= 255) {
        p[0] = c.r;
        p[1] = c.g;
        p[2] = c.b;
        return;
    }
    p[0] = static_cast<uint8_t>((p[0] * (255 - a) + c.r * a + 127) / 255);
    p[1] = static_cast<uint8_t>((p[1] * (255 - a) + c.g * a + 127) / 255);
    p[2] = static_cast<uint8_t>((p[2] * (255 - a) + c.b * a + 127) / 255);
}

void fill_rect(Image& img, int x0, int y0, int x1, int y1, Rgb c) {
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    x1 = std::min(img.w - 1, x1);
    y1 = std::min(img.h - 1, y1);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) put(img, x, y, c);
}

void draw_rect(Image& img, int x0, int y0, int x1, int y1, Rgb c, int width) {
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    for (int i = 0; i < std::max(1, width); ++i) {
        int a = x0 + i, b = y0 + i, cc = x1 - i, d = y1 - i;
        if (a > cc || b > d) break;
        fill_rect(img, a, b, cc, b, c);
        fill_rect(img, a, d, cc, d, c);
        fill_rect(img, a, b, a, d, c);
        fill_rect(img, cc, b, cc, d, c);
    }
}

void draw_line(Image& img, int x0, int y0, int x1, int y1, Rgb c, int width) {
    int half = std::max(1, width) / 2;
    int lo = -half, hi = std::max(1, width) - half - 1;
    int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (;;) {
        if (width <= 1)
            put(img, x0, y0, c);
        else
            fill_rect(img, x0 + lo, y0 + lo, x0 + hi, y0 + hi, c);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void fill_polygon_alpha(Image& img, const std::vector<std::pair<int, int>>& pts, Rgb c, int alpha) {
    if (pts.size() < 3) return;
    int ymin = img.h, ymax = -1;
    for (const auto& p : pts) {
        ymin = std::min(ymin, p.second);
        ymax = std::max(ymax, p.second);
    }
    ymin = std::max(0, ymin);
    ymax = std::min(img.h - 1, ymax);
    std::vector<double> xs;
    size_t n = pts.size();
    for (int y = ymin; y <= ymax; ++y) {
        double yc = y + 0.5;
        xs.clear();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            double yi = pts[i].second, yj = pts[j].second;
            if ((yi > yc) != (yj > yc)) {
                double xi = pts[i].first, xj = pts[j].first;
                xs.push_back(xi + (yc - yi) * (xj - xi) / (yj - yi));
            }
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            int a = std::max(0, static_cast<int>(std::ceil(xs[k] - 0.5)));
            int b = std::min(img.w - 1, static_cast<int>(std::floor(xs[k + 1] - 0.5)));
            for (int x = a; x <= b; ++x) blend(img, x, y, c, alpha);
        }
    }
}

void fill_ellipse(Image& img, int x0, int y0, int x1, int y1, Rgb fill, std::optional<Rgb> outline) {
    double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0, rx = (x1 - x0) / 2.0, ry = (y1 - y0) / 2.0;
    if (rx <= 0 || ry <= 0) return;
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            double u = (x - cx) / rx, v = (y - cy) / ry;
            double d = u * u + v * v;
            if (d <= 1.0) {
                bool edge = outline && d > (1.0 - 2.0 / std::max(rx, ry));
                put(img, x, y, edge ? *outline : fill);
            }
        }
}

// ------------------------------------------------------------------ text
static std::vector<uint32_t> utf8_cps(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        size_t n = 1;
        if (c >= 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            n = 4;
        } else if (c >= 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            n = 3;
        } else if (c >= 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            n = 2;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::shared_ptr<Font> Font::load(const std::string& path) {
    auto f = std::make_shared<Font>();
    if (!read_file(path, f->data_) || f->data_.size() < 12) return nullptr;
    auto info = std::make_shared<stbtt_fontinfo>();
    const auto* d = reinterpret_cast<const unsigned char*>(f->data_.data());
    if (!stbtt_InitFont(info.get(), d, stbtt_GetFontOffsetForIndex(d, 0))) return nullptr;
    f->info_ = info;
    return f;
}

std::shared_ptr<Font> Font::load_default() {
    static const std::shared_ptr<Font> cached = [] {  // thread-safe one-time initialisation
        std::vector<std::string> cands;
        if (const char* e = std::getenv("AIBOX_FONT")) cands.emplace_back(e);
        for (const char* p : {"/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"})
            cands.emplace_back(p);
        for (const auto& p : cands)
            if (auto f = load(p)) return f;
        LOGW("aibox.annotate", "no TrueType font found (AIBOX_FONT / DejaVu): event images get no text");
        return std::shared_ptr<Font>();
    }();
    return cached;
}

void Font::text_bbox(const std::string& text, int size, int& l, int& t, int& r, int& b) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_.get());
    float scale = stbtt_ScaleForMappingEmToPixels(info, static_cast<float>(size));
    int asc, desc, gap;
    stbtt_GetFontVMetrics(info, &asc, &desc, &gap);
    int base = static_cast<int>(std::lround(static_cast<float>(asc) * scale));
    double pen = 0;
    bool any = false;
    l = t = 1 << 30;
    r = b = -(1 << 30);
    int prev = 0;
    for (uint32_t cp : utf8_cps(text)) {
        int g = stbtt_FindGlyphIndex(info, static_cast<int>(cp));
        if (prev) pen += static_cast<float>(stbtt_GetGlyphKernAdvance(info, prev, g)) * scale;
        int adv, lsb;
        stbtt_GetGlyphHMetrics(info, g, &adv, &lsb);
        int x0, y0, x1, y1;
        stbtt_GetGlyphBitmapBox(info, g, scale, scale, &x0, &y0, &x1, &y1);
        if (x1 > x0 && y1 > y0) {
            int px = static_cast<int>(std::floor(pen));
            l = std::min(l, px + x0);
            r = std::max(r, px + x1);
            t = std::min(t, base + y0);
            b = std::max(b, base + y1);
            any = true;
        }
        pen += static_cast<float>(adv) * scale;
        prev = g;
    }
    if (!any) {
        l = 0;
        t = 0;
        r = static_cast<int>(std::ceil(pen));
        b = size;
    }
}

void Font::draw(Image& img, int x, int y, const std::string& text, int size, Rgb fill, int stroke, Rgb sfill) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_.get());
    int l, t, r, b;
    text_bbox(text, size, l, t, r, b);
    int pad = stroke + 1;
    int mw = r - l + 2 * pad, mh = b - t + 2 * pad;
    if (mw <= 0 || mh <= 0 || mw > 20000 || mh > 4000) return;
    std::vector<uint8_t> mask(static_cast<size_t>(mw) * mh, 0);
    float scale = stbtt_ScaleForMappingEmToPixels(info, static_cast<float>(size));
    int asc, desc, gap;
    stbtt_GetFontVMetrics(info, &asc, &desc, &gap);
    int base = static_cast<int>(std::lround(static_cast<float>(asc) * scale));
    double pen = 0;
    int prev = 0;
    for (uint32_t cp : utf8_cps(text)) {
        int g = stbtt_FindGlyphIndex(info, static_cast<int>(cp));
        if (prev) pen += static_cast<float>(stbtt_GetGlyphKernAdvance(info, prev, g)) * scale;
        int adv, lsb;
        stbtt_GetGlyphHMetrics(info, g, &adv, &lsb);
        int x0, y0, x1, y1;
        stbtt_GetGlyphBitmapBox(info, g, scale, scale, &x0, &y0, &x1, &y1);
        int gw = x1 - x0, gh = y1 - y0;
        if (gw > 0 && gh > 0) {
            std::vector<uint8_t> gl(static_cast<size_t>(gw) * gh);
            stbtt_MakeGlyphBitmap(info, gl.data(), gw, gh, gw, scale, scale, g);
            int ox = static_cast<int>(std::floor(pen)) + x0 - l + pad;
            int oy = base + y0 - t + pad;
            for (int yy = 0; yy < gh; ++yy)
                for (int xx = 0; xx < gw; ++xx) {
                    int mx = ox + xx, my = oy + yy;
                    if (mx < 0 || my < 0 || mx >= mw || my >= mh) continue;
                    uint8_t& m = mask[static_cast<size_t>(my) * mw + mx];
                    m = std::max(m, gl[static_cast<size_t>(yy) * gw + xx]);
                }
        }
        pen += static_cast<float>(adv) * scale;
        prev = g;
    }
    int ox = x + l - pad, oy = y + t - pad;
    if (stroke > 0) {
        std::vector<uint8_t> dil(mask.size(), 0);
        for (int my = 0; my < mh; ++my)
            for (int mx = 0; mx < mw; ++mx) {
                uint8_t v = 0;
                for (int dy = -stroke; dy <= stroke; ++dy)
                    for (int dx = -stroke; dx <= stroke; ++dx) {
                        if (dx * dx + dy * dy > stroke * stroke + stroke) continue;
                        int sx = mx + dx, sy = my + dy;
                        if (sx < 0 || sy < 0 || sx >= mw || sy >= mh) continue;
                        v = std::max(v, mask[static_cast<size_t>(sy) * mw + sx]);
                    }
                dil[static_cast<size_t>(my) * mw + mx] = v;
            }
        for (int my = 0; my < mh; ++my)
            for (int mx = 0; mx < mw; ++mx) blend(img, ox + mx, oy + my, sfill, dil[static_cast<size_t>(my) * mw + mx]);
    }
    for (int my = 0; my < mh; ++my)
        for (int mx = 0; mx < mw; ++mx) blend(img, ox + mx, oy + my, fill, mask[static_cast<size_t>(my) * mw + mx]);
}

}  // namespace aibox
