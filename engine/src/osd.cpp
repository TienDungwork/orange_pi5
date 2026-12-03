// Annotated video out: draw boxes on the processed frame, VPU H.264 encode, RTSP push (see osd.hpp).
#include "osd.hpp"
#include "image.hpp"
#include "mvx.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sys/eventfd.h>
#include <thread>
#include <unistd.h>

#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

#ifdef AIBOX_HAVE_LIBAV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/frame.h>
}
#endif

namespace aibox {

namespace {

// ------------------------------------------------------------------ text: ASCII glyphs of one TrueType font
struct Glyph {
    std::vector<uint8_t> a;  // alpha w x h
    int w = 0, h = 0, xoff = 0, yoff = 0, adv = 0;
};

class GlyphFont {
public:
    static GlyphFont* get() {
        static GlyphFont* f = [] {
            auto* g = new GlyphFont();
            if (!g->load()) { delete g; return static_cast<GlyphFont*>(nullptr); }
            return g;
        }();
        return f;
    }
    // glyphs 32..126 at this pixel size (cached; one size per frame height in practice)
    const std::vector<Glyph>& glyphs(int px, int& ascent) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = cache_.find(px);
        if (it == cache_.end()) {
            std::vector<Glyph> gs(95);
            const float sc = stbtt_ScaleForPixelHeight(&info_, float(px));
            for (int c = 32; c < 127; ++c) {
                Glyph& g = gs[size_t(c - 32)];
                int adv = 0, lsb = 0;
                stbtt_GetCodepointHMetrics(&info_, c, &adv, &lsb);
                g.adv = int(std::lround(adv * sc));
                unsigned char* b = stbtt_GetCodepointBitmap(&info_, sc, sc, c, &g.w, &g.h, &g.xoff, &g.yoff);
                if (b) {
                    g.a.assign(b, b + size_t(g.w) * size_t(g.h));
                    stbtt_FreeBitmap(b, nullptr);
                }
            }
            int asc = 0, desc = 0, gap = 0;
            stbtt_GetFontVMetrics(&info_, &asc, &desc, &gap);
            asc_[px] = int(std::lround(asc * sc));
            it = cache_.emplace(px, std::move(gs)).first;
        }
        ascent = asc_[px];
        return it->second;
    }

private:
    bool load() {
        std::vector<std::string> cands;
        if (const char* e = std::getenv("AIBOX_FONT")) cands.emplace_back(e);
        for (const char* p : {"/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                              "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"})
            cands.emplace_back(p);
        for (auto& p : cands) {
            std::ifstream f(p, std::ios::binary);
            if (!f) continue;
            data_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            const auto* d = reinterpret_cast<const unsigned char*>(data_.data());
            if (data_.size() > 12 && stbtt_InitFont(&info_, d, stbtt_GetFontOffsetForIndex(d, 0))) return true;
        }
        logf("warn", "osd: no TrueType font (AIBOX_FONT / DejaVu): boxes without labels");
        return false;
    }
    std::string data_;
    stbtt_fontinfo info_{};
    std::mutex mu_;
    std::map<int, std::vector<Glyph>> cache_;
    std::map<int, int> asc_;
};

// ------------------------------------------------------------------ drawing (class colours as B, G, R)
struct Bgr { uint8_t b, g, r; };

Bgr class_color(const std::string& cls) {  // the web's CLASS_COLORS (core/src/liveview.cpp)
    static const std::map<std::string, uint32_t> m = {
        {"person", 0x06b6d4}, {"car", 0x22c55e}, {"motorbike", 0x84cc16}, {"bicycle", 0xa3e635}, {"bus", 0x10b981},
        {"truck", 0x14b8a6}, {"fire", 0xf97316}, {"smoke", 0x94a3b8}, {"plate", 0xeab308}, {"face", 0x8b5cf6},
        {"head", 0x8b5cf6}};
    auto it = m.find(cls);
    const uint32_t c = it != m.end() ? it->second : 0xe5e7eb;
    return {uint8_t(c & 0xff), uint8_t((c >> 8) & 0xff), uint8_t((c >> 16) & 0xff)};
}

struct AVFrameRef { uint8_t* y; int ys; uint8_t* uv; int uvs; };

// BT.601 limited range, the decoder's / VPU's convention (image.cpp)
struct Yuv { uint8_t y, u, v; };
Yuv to_yuv(Bgr c) {
    const int r = c.r, g = c.g, b = c.b;
    return {uint8_t(16 + ((66 * r + 129 * g + 25 * b + 128) >> 8)), uint8_t(128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8)),
            uint8_t(128 + ((112 * r - 94 * g - 18 * b + 128) >> 8))};
}

// drawing straight into the encoder's NV12 picture (Y plane + interleaved UV at half resolution): no BGR0 copy of the
// frame (8.3 MB per 1080p buffer and a CPU colour conversion per frame); shapes are snapped to even pixels so the
// 2x2 chroma blocks stay whole
struct Canvas {
    uint8_t* y;
    int ys;
    uint8_t* uv;
    int uvs, w, h;
    void fill(int x0, int y0, int x1, int y1, Bgr c) {
        x0 = std::max(0, x0 & ~1); y0 = std::max(0, y0 & ~1); x1 = std::min(w, (x1 + 1) & ~1); y1 = std::min(h, (y1 + 1) & ~1);
        if (x1 <= x0 || y1 <= y0) return;
        const Yuv k = to_yuv(c);
        for (int r = y0; r < y1; ++r) std::memset(y + size_t(r) * size_t(ys) + size_t(x0), k.y, size_t(x1 - x0));
        for (int r = y0 / 2; r < y1 / 2; ++r) {
            uint8_t* q = uv + size_t(r) * size_t(uvs) + size_t(x0);
            for (int x = x0; x < x1; x += 2, q += 2) { q[0] = k.u; q[1] = k.v; }
        }
    }
    void rect(int x0, int y0, int x1, int y1, int t, Bgr c) {
        fill(x0, y0, x1, y0 + t, c);
        fill(x0, y1 - t, x1, y1, c);
        fill(x0, y0, x0 + t, y1, c);
        fill(x1 - t, y0, x1, y1, c);
    }
    // label: text on a filled box whose bottom-left is (x, y_bottom); flipped below y_bottom when off the top
    void label(int x, int y_bottom, const std::string& text, int px, Bgr bg) {
        GlyphFont* f = GlyphFont::get();
        if (!f || text.empty()) return;
        int asc = 0;
        const auto& gs = f->glyphs(px, asc);
        int tw = 0;
        for (char ch : text) tw += gs[size_t(std::clamp(int(uint8_t(ch)), 32, 126) - 32)].adv;
        const int pad = std::max(2, px / 6), bh = px + 2 * pad, bw = tw + 2 * pad;
        int top = y_bottom - bh;
        if (top < 0) top = y_bottom;
        x = std::clamp(x, 0, std::max(0, w - bw));
        fill(x, top, x + bw, top + bh, bg);
        // dark text on the (light) class colours: luma towards black, chroma left to the box colour
        int pen = x + pad;
        const int base = top + pad + asc - (asc - px * 3 / 4) / 2;
        for (char ch : text) {
            const Glyph& g = gs[size_t(std::clamp(int(uint8_t(ch)), 32, 126) - 32)];
            for (int gy = 0; gy < g.h; ++gy) {
                const int yy = base + g.yoff + gy;
                if (yy < 0 || yy >= h) continue;
                for (int gx = 0; gx < g.w; ++gx) {
                    const int xx = pen + g.xoff + gx;
                    const unsigned a = g.a[size_t(gy) * size_t(g.w) + size_t(gx)];
                    if (!a || xx < 0 || xx >= w) continue;
                    uint8_t* q = y + size_t(yy) * size_t(ys) + size_t(xx);
                    *q = uint8_t((*q * (255 - a) + 16 * a) / 255);
                }
            }
            pen += g.adv;
        }
    }
};

// one plane (1 or 2 interleaved channels) scaled down by bilinear sampling (exact 2x: 2x2 average)
void scale_plane(const uint8_t* s, int sw, int sh, int ss, uint8_t* d, int dw, int dh, int ds, int ch) {
    if (sw == 2 * dw && sh == 2 * dh) {
        for (int y = 0; y < dh; ++y) {
            const uint8_t* r0 = s + size_t(2 * y) * size_t(ss);
            const uint8_t* r1 = r0 + ss;
            uint8_t* o = d + size_t(y) * size_t(ds);
            for (int x = 0; x < dw; ++x)
                for (int c = 0; c < ch; ++c) {
                    const size_t i = size_t(2 * x) * size_t(ch) + size_t(c);
                    o[size_t(x) * size_t(ch) + size_t(c)] = uint8_t((r0[i] + r0[i + size_t(ch)] + r1[i] + r1[i + size_t(ch)] + 2) >> 2);
                }
        }
        return;
    }
    // bilinear in 8-bit fixed point, two passes per output row: the two source rows are blended into one row (a plain
    // loop over bytes, vectorised by the compiler), that row is then sampled through a table of positions and weights
    // (the float version cost 12 ms for a 1080p -> 720p NV12 picture)
    struct Tap { int i; int w; };  // source sample index (per channel), weight of the next sample (0..256)
    std::vector<Tap> taps(static_cast<size_t>(dw));
    const double fx = double(sw) / double(dw), fy = double(sh) / double(dh);
    for (int x = 0; x < dw; ++x) {
        const double sx = std::max(0.0, (double(x) + 0.5) * fx - 0.5);
        const int x0 = std::min(int(sx), sw - 1);
        taps[size_t(x)] = {x0, x0 + 1 < sw ? int(std::lround((sx - double(x0)) * 256.0)) : 0};
    }
    std::vector<uint8_t> row(size_t(sw) * size_t(ch) + size_t(ch));
    const size_t rn = size_t(sw) * size_t(ch);
    for (int y = 0; y < dh; ++y) {
        const double sy = std::max(0.0, (double(y) + 0.5) * fy - 0.5);
        const int y0 = std::min(int(sy), sh - 1), y1 = std::min(y0 + 1, sh - 1);
        const int wy = int(std::lround((sy - double(y0)) * 256.0));
        const uint8_t* r0 = s + size_t(y0) * size_t(ss);
        const uint8_t* r1 = s + size_t(y1) * size_t(ss);
        uint8_t* t = row.data();
        for (size_t i = 0; i < rn; ++i) t[i] = uint8_t((r0[i] * (256 - wy) + r1[i] * wy + 128) >> 8);
        for (int c = 0; c < ch; ++c) t[rn + size_t(c)] = t[rn - size_t(ch) + size_t(c)];  // the sample past the end
        uint8_t* o = d + size_t(y) * size_t(ds);
        if (ch == 1) {
            for (int x = 0; x < dw; ++x) {
                const Tap k = taps[size_t(x)];
                o[x] = uint8_t((t[k.i] * (256 - k.w) + t[k.i + 1] * k.w + 128) >> 8);
            }
        } else {
            for (int x = 0; x < dw; ++x) {
                const Tap k = taps[size_t(x)];
                const uint8_t* q = t + size_t(k.i) * 2;
                o[2 * x] = uint8_t((q[0] * (256 - k.w) + q[2] * k.w + 128) >> 8);
                o[2 * x + 1] = uint8_t((q[1] * (256 - k.w) + q[3] * k.w + 128) >> 8);
            }
        }
    }
}

// a tight NV12 picture (sw x sh, Y then UV) into the encoder frame's planes, scaled when the sizes differ
void nv12_into(const uint8_t* src, int sw, int sh, const AVFrameRef& f, int dw, int dh) {
    const uint8_t* sy = src;
    const uint8_t* suv = src + size_t(sw) * size_t(sh);
    if (sw == dw && sh == dh) {
        for (int r = 0; r < dh; ++r) std::memcpy(f.y + size_t(r) * size_t(f.ys), sy + size_t(r) * size_t(sw), size_t(dw));
        for (int r = 0; r < dh / 2; ++r) std::memcpy(f.uv + size_t(r) * size_t(f.uvs), suv + size_t(r) * size_t(sw), size_t(dw));
        return;
    }
    scale_plane(sy, sw, sh, sw, f.y, dw, dh, f.ys, 1);
    scale_plane(suv, sw / 2, sh / 2, sw, f.uv, dw / 2, dh / 2, f.uvs, 2);
}

// packed RGB24 (frames of the RGB decode paths) -> NV12 planes at the same size, BT.601 limited
void rgb_into(const uint8_t* src, int w, int h, const AVFrameRef& f) {
    for (int r = 0; r < h; ++r) {
        const uint8_t* s = src + size_t(r) * size_t(w) * 3;
        uint8_t* o = f.y + size_t(r) * size_t(f.ys);
        for (int x = 0; x < w; ++x, s += 3) o[x] = uint8_t(16 + ((66 * s[0] + 129 * s[1] + 25 * s[2] + 128) >> 8));
    }
    for (int r = 0; r < h / 2; ++r) {
        const uint8_t* s = src + size_t(2 * r) * size_t(w) * 3;
        uint8_t* o = f.uv + size_t(r) * size_t(f.uvs);
        for (int x = 0; x < w / 2; ++x, s += 6) {
            const int R = s[0], G = s[1], B = s[2];
            o[2 * x] = uint8_t(128 + ((-38 * R - 74 * G + 112 * B + 128) >> 8));
            o[2 * x + 1] = uint8_t(128 + ((112 * R - 94 * G - 18 * B + 128) >> 8));
        }
    }
}

// H.264 Annex B: bit n set = a NAL unit of type n in the buffer
int nal_types(const uint8_t* p, int n) {
    int m = 0;
    for (int i = 0; i + 3 < n; ++i)
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
            m |= 1 << (p[i + 3] & 0x1f);
            i += 3;
        }
    return m;
}

// the SPS / PPS NAL units of an Annex B buffer, each behind a 4-byte start code
std::vector<uint8_t> param_sets(const uint8_t* p, int n) {
    std::vector<uint8_t> out;
    std::vector<int> starts;  // first byte after each start code
    for (int i = 0; i + 2 < n; ++i)
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) { starts.push_back(i + 3); i += 2; }
    for (size_t k = 0; k < starts.size(); ++k) {
        const int b = starts[k];
        int e = k + 1 < starts.size() ? starts[k + 1] - 3 : n;
        while (e > b && p[e - 1] == 0) --e;  // the zero of a following 4-byte start code
        const int t = p[b] & 0x1f;
        if (t != 7 && t != 8) continue;
        out.insert(out.end(), {0, 0, 0, 1});
        out.insert(out.end(), p + b, p + e);
    }
    return out;
}

// ------------------------------------------------------------------ settings
struct OsdCfg {
    bool all = false;
    std::vector<std::string> cams;
    std::string url = "rtsp://127.0.0.1:8554/osd/{cam}";
    int kbps = 4000;
    double fps = 0;  // output frame rate cap (0 = every processed frame)
    int height = 0;  // output height, scaled down on the CPU before the encoder (0 = the decoded frame size)
    OsdCfg() {
        auto env = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? v : ""; };
        const Options& o = opts();
        std::string c = !o.osd_cams.empty() ? o.osd_cams : env("AIBOX_OSD_CAMS");
        if (c == "all") all = true;
        else cams = split_list(c);
        if (!o.osd_url.empty()) url = o.osd_url;
        else if (!env("AIBOX_OSD_URL").empty()) url = env("AIBOX_OSD_URL");
        if (o.osd_kbps > 0) kbps = o.osd_kbps;
        else if (!env("AIBOX_OSD_KBPS").empty()) kbps = std::max(200, std::atoi(env("AIBOX_OSD_KBPS").c_str()));
        if (o.osd_fps > 0) fps = o.osd_fps;
        else if (!env("AIBOX_OSD_FPS").empty()) fps = std::max(0.0, std::atof(env("AIBOX_OSD_FPS").c_str()));
        if (o.osd_height > 0) height = o.osd_height;
        else if (!env("AIBOX_OSD_HEIGHT").empty()) height = std::max(0, std::atoi(env("AIBOX_OSD_HEIGHT").c_str()));
    }
    bool on(const std::string& cam) const { return all || std::find(cams.begin(), cams.end(), cam) != cams.end(); }
    bool any() const { return all || !cams.empty(); }
};
const OsdCfg& cfg() { static const OsdCfg c; return c; }

// plate text per (camera, vehicle track) for the labels
std::mutex g_notes_mu;
struct Note { std::string text; double t = 0; };
std::map<std::string, Note> g_notes;

std::string note_key(const std::string& cam, int track) { return cam + "/" + std::to_string(track); }

// ------------------------------------------------------------------ one camera's output
class OsdOut {
public:
    explicit OsdOut(std::string cam) : cam_(std::move(cam)), evfd_(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)), th_([this] { loop(); }) {}
    ~OsdOut() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        wake();
        th_.join();
        if (evfd_ >= 0) ::close(evfd_);
    }
    void push(const FramePtr& fr, int sw, int sh, std::vector<OsdBox> boxes) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cfg().fps > 0) {  // the first frame of each 1/fps slot
                const double period = 1000.0 / cfg().fps, t = fr->t_mono;
                if (t < next_t_) return;
                next_t_ = std::max(next_t_ + period, t - period / 2);
            }
            if (q_.size() >= 2) { q_.pop_front(); ++dropped_; }
            q_.push_back({fr, sw, sh, std::move(boxes)});
        }
        wake();
    }

private:
    struct Item { FramePtr fr; int sw, sh; std::vector<OsdBox> boxes; };

    void wake() {
        const uint64_t one = 1;
        if (evfd_ >= 0 && ::write(evfd_, &one, sizeof one) < 0) {}
    }

    // Sleeps on the frame queue's eventfd and on the direct encoder's fd: a packet goes to the RTSP session when the
    // VPU finishes it (under load 100-300 ms after its picture went in), not when the next picture happens to come.
    void loop() {
        double stat_t = mono_ms();
        double last_in = mono_ms();
        for (;;) {
            pollfd p[2] = {{evfd_, POLLIN, 0}, {enc_fd(), POLLIN, 0}};
            const int pr = ::poll(p, p[1].fd >= 0 ? 2 : 1, 1000);
            if (pr < 0 && errno != EINTR) break;
            if (pr > 0 && p[1].fd >= 0 && p[1].revents) packets();
            bool had = false;
            if (pr > 0 && p[0].revents) {
                uint64_t v;
                if (::read(evfd_, &v, sizeof v) < 0) {}
                for (;;) {
                    Item it;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (stop_ || q_.empty()) break;
                        it = std::move(q_.front());
                        q_.pop_front();
                    }
                    frame(it);
                    had = true;
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) break;
            }
            const double now = mono_ms();
            if (had) last_in = now;
            else if (now - last_in >= 10000) { close(); last_in = now; }  // camera idle / gone: release encoder + RTSP
            if (now - stat_t >= 60000) {
                logf("info", "osd camera %s: %lld frames in, %lld packets out, %lld dropped, draw %.1f ms, encode+send %.1f ms, %s",
                     cam_.c_str(), frames_, packets_, dropped_.load(), frames_ ? draw_ms_ / double(frames_) : 0.0,
                     frames_ ? enc_ms_ / double(frames_) : 0.0, url_.c_str());
                stat_t = now;
                frames_ = packets_ = 0; draw_ms_ = enc_ms_ = 0; dropped_ = 0;
            }
        }
        close();
    }

#ifdef AIBOX_HAVE_LIBAV
    bool open(int w, int h) {
        close();
        const double now = mono_ms();
        if (now < retry_at_) return false;
        retry_at_ = now + 3000;  // after a failure, try again in 3 s
        url_ = cfg().url;
        const size_t k = url_.find("{cam}");
        if (k != std::string::npos) url_.replace(k, 5, cam_);
        direct_ = opts().vpu_direct && direct_ok_;
        if (direct_) {
            mvx::EncCfg ec;
            ec.w = w;
            ec.h = h;
            ec.fps = gop_ / 2;
            ec.kbps = cfg().kbps;
            ec.gop = gop_;
            ec.priority = opts().vpu_enc_prio;  // default 3: behind the analysis decoders in the VPU's queue
            std::string err;
            if (!enc_.open(ec, &err)) {
                logf("warn", "osd camera %s: direct VPU encoder: %s, using libavcodec", cam_.c_str(), err.c_str());
                direct_ = direct_ok_ = false;
            }
        }
        // RK3588: the MPP encoder (rockchip ffmpeg h264_rkmpp); pi6: the CIX VPU (h264_v4l2m2m). Options the chosen
        // encoder does not know (num_*_buffers on rkmpp) are ignored by avcodec_open2.
        const AVCodec* codec = direct_ ? nullptr : avcodec_find_encoder_by_name("h264_rkmpp");
        if (!direct_ && !codec) codec = avcodec_find_encoder_by_name("h264_v4l2m2m");
        if (!direct_ && !codec) { logf("warn", "osd: no h264_rkmpp / h264_v4l2m2m encoder"); return false; }
        if (avformat_alloc_output_context2(&fc_, nullptr, "rtsp", url_.c_str()) < 0 || !fc_) { close(); return false; }
        if (direct_) {
            AVStream* st = avformat_new_stream(fc_, nullptr);
            st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
            st->codecpar->codec_id = AV_CODEC_ID_H264;
            st->codecpar->width = w;
            st->codecpar->height = h;
            st->codecpar->format = AV_PIX_FMT_YUV420P;
            st->codecpar->bit_rate = int64_t(cfg().kbps) * 1000;
            st->time_base = AVRational{1, 90000};
            AVDictionary* o = nullptr;
            av_dict_set(&o, "rtsp_transport", "tcp", 0);
            const int r = avformat_write_header(fc_, &o);
            av_dict_free(&o);
            if (r < 0) {
                logf("warn", "osd camera %s: RTSP %s refused (go2rtc stream missing?)", cam_.c_str(), url_.c_str());
                close();
                return false;
            }
            pkt_ = av_packet_alloc();
            w_ = w; h_ = h;
            pts0_ = -1; last_pts_ = -1; last_dts_ = -1;
            hdr_.clear();
            n_sent_ = 0;
            n_logged_ = 0;
            opened_ = true;
            logf("info", "osd camera %s: %dx%d H.264 %d kb/s -> %s (direct VPU encoder, %s)", cam_.c_str(), w, h, cfg().kbps,
                 url_.c_str(), enc_.info().c_str());
            return true;
        }
        cc_ = avcodec_alloc_context3(codec);
        cc_->width = w;
        cc_->height = h;
        cc_->pix_fmt = AV_PIX_FMT_NV12;  // the VPU's own format (BGR0 input: 8.3 MB per 1080p buffer + a CPU conversion)
        cc_->time_base = AVRational{1, 1000};
        cc_->framerate = AVRational{gop_ / 2, 1};
        cc_->bit_rate = int64_t(cfg().kbps) * 1000;
        cc_->gop_size = gop_;
        cc_->max_b_frames = 0;
        if (fc_->oformat->flags & AVFMT_GLOBALHEADER) cc_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        // V4L2 buffers: the CIX libavcodec's defaults (8 input frames of 8 MB in BGR0 1080p + 10 bitstream buffers) were
        // +1.7 GB at 14 cameras;
        // the mvx encoder needs at least 6 (fewer: avcodec_open2 fails or no packet ever comes out)
        AVDictionary* eo = nullptr;
        av_dict_set_int(&eo, "num_output_buffers", 6, 0);
        av_dict_set_int(&eo, "num_capture_buffers", 4, 0);
        // the CIX libavcodec's own options win over gop_size / max_b_frames: its defaults are g=120, bf=3 (an IDR
        // every 8 s at 15 fps, B-frames = more latency) and level 1
        av_dict_set_int(&eo, "g", gop_, 0);
        av_dict_set_int(&eo, "bf", 0, 0);
        av_dict_set(&eo, "level", "4.1", 0);
        const int oe = avcodec_open2(cc_, codec, &eo);
        av_dict_free(&eo);
        if (oe < 0) { logf("warn", "osd camera %s: encoder open failed", cam_.c_str()); close(); return false; }
        AVStream* st = avformat_new_stream(fc_, nullptr);
        avcodec_parameters_from_context(st->codecpar, cc_);
        st->time_base = AVRational{1, 90000};
        AVDictionary* o = nullptr;
        av_dict_set(&o, "rtsp_transport", "tcp", 0);
        const int r = avformat_write_header(fc_, &o);
        av_dict_free(&o);
        if (r < 0) {
            logf("warn", "osd camera %s: RTSP %s refused (go2rtc stream missing?)", cam_.c_str(), url_.c_str());
            close();
            return false;
        }
        // a ring of pictures: the CIX h264_v4l2m2m encoder queues the frame's memory to the VPU without a copy or a
        // reference (up to num_output_buffers = 6 in flight), so refilling one AVFrame overwrote pictures still being
        // encoded (moving objects left block trails). kRing > 6 + 1 keeps every queued picture untouched.
        for (auto& f : ring_) {
            f = av_frame_alloc();
            f->format = AV_PIX_FMT_NV12;
            f->width = w;
            f->height = h;
            av_frame_get_buffer(f, 64);
        }
        ring_i_ = 0;
        frm_ = ring_[0];
        pkt_ = av_packet_alloc();
        w_ = w; h_ = h;
        pts0_ = -1; last_pts_ = -1; last_dts_ = -1;
        hdr_.clear();
        n_sent_ = 0;
        n_logged_ = 0;
        opened_ = true;
        logf("info", "osd camera %s: %dx%d H.264 %d kb/s -> %s", cam_.c_str(), w, h, cfg().kbps, url_.c_str());
        return true;
    }
    int enc_fd() const { return direct_ && opened_ ? enc_.fd() : -1; }
    void close() {
        if (fc_ && opened_) av_write_trailer(fc_);
        opened_ = false;
        enc_.close();
        for (auto& f : ring_) av_frame_free(&f);
        frm_ = nullptr;
        av_packet_free(&pkt_);
        avcodec_free_context(&cc_);
        if (fc_) { avformat_free_context(fc_); fc_ = nullptr; }
        w_ = h_ = 0;
    }
    void frame(Item& it) {
        // output size: the decoded frame, or scaled down to cfg().height (even sizes, same aspect): at 32 cameras a
        // 1080p BGR0 encoder costs ~56 MB each and saturates the VPU; 960x540 is a quarter of both
        int ow = it.sw, oh = it.sh;
        if (cfg().height > 0 && cfg().height < it.sh) {
            oh = cfg().height & ~1;
            ow = int(std::lround(double(it.sw) * oh / it.sh)) & ~1;
        }
        if (!opened_ || ow != w_ || oh != h_) {
            if (!open(ow, oh)) return;
        }
        const double t0 = mono_ms();
        mvx::EncPicture pic;
        if (direct_) {
            // drawn straight into one of the encoder's own input buffers (no ring, no copy at the VPU); every
            // buffer still inside the VPU = it is behind: this frame is dropped, the stream's rate follows the VPU
            if (!enc_.picture(pic)) { ++dropped_; return; }
        } else {
            frm_ = ring_[ring_i_];
            ring_i_ = (ring_i_ + 1) % kRing;
        }
        const AVFrameRef fp = direct_ ? AVFrameRef{pic.y, pic.stride, pic.uv, pic.stride}
                                      : AVFrameRef{frm_->data[0], frm_->linesize[0], frm_->data[1], frm_->linesize[1]};
        if (it.fr->nv12) {
            nv12_into(it.fr->px(), it.sw, it.sh, fp, ow, oh);
        } else if (ow == it.sw && oh == it.sh) {
            rgb_into(it.fr->px(), it.sw, it.sh, fp);
        } else {  // RGB decode path and a smaller output: scale the RGB first
            small_.resize(size_t(ow) * size_t(oh) * 3);
            resize_rgb(it.fr->px(), it.sw, it.sh, small_.data(), ow * 3, ow, oh);
            rgb_into(small_.data(), ow, oh, fp);
        }
        const float k = float(ow) / float(it.sw);
        int64_t pts = it.fr->t_epoch;
        it.fr.reset();  // the decoded frame goes back to the camera's pool
        Canvas cv{fp.y, fp.ys, fp.uv, fp.uvs, ow, oh};
        const int th = std::max(2, oh / 360), px = std::max(12, oh / 40);
        {
            std::lock_guard<std::mutex> lk(g_notes_mu);
            for (auto& b : it.boxes) {
                const Bgr c = class_color(b.cls);
                const int x1 = int(b.x1 * k), y1 = int(b.y1 * k), x2 = int(b.x2 * k), y2 = int(b.y2 * k);
                cv.rect(x1, y1, x2, y2, b.held ? std::max(1, th / 2) : th, c);
                std::string lab = b.cls;
                auto n = g_notes.find(note_key(cam_, b.track));
                if (n != g_notes.end()) lab = n->second.text;
                cv.label(x1, y1, lab, px, c);
            }
        }
        const double t1 = mono_ms();
        if (pts0_ < 0) pts0_ = pts;
        pts -= pts0_;
        if (pts <= last_pts_) pts = last_pts_ + 1;
        last_pts_ = pts;
        // an IDR every 2 s (the encoder's own GOP setting is not reliable): a viewer can join at most 2 s later
        const bool idr = n_sent_++ % gop_ == 0;
        if (direct_) {
            if (!enc_.submit(pic, pts, idr)) {
                logf("warn", "osd camera %s: the VPU encoder refused a picture, reopening", cam_.c_str());
                close();
                return;
            }
            ++frames_;
            draw_ms_ += t1 - t0;
            packets();
            enc_ms_ += mono_ms() - t1;
            return;
        }
        frm_->pts = pts;
        frm_->pict_type = idr ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
        if (avcodec_send_frame(cc_, frm_) < 0) { close(); return; }
        for (;;) {
            const int r = avcodec_receive_packet(cc_, pkt_);
            if (r < 0) break;
            if (!write_packet()) return;
        }
        ++frames_;
        draw_ms_ += t1 - t0;
        enc_ms_ += mono_ms() - t1;
    }
    // the direct encoder's finished packets -> the RTSP session
    void packets() {
        if (!direct_ || !opened_) return;
        mvx::EncPacket k;
        for (;;) {
            const int r = enc_.recv(k);
            if (r < 0) { close(); return; }
            if (r == 0) return;
            const bool ok = av_new_packet(pkt_, int(k.size)) == 0;
            if (ok) {
                std::memcpy(pkt_->data, k.data, k.size);
                pkt_->pts = pkt_->dts = k.pts;
            }
            enc_.release(k);
            if (ok && !write_packet()) return;
        }
    }
    // pkt_ (time base 1/1000) -> RTSP; false = the session was closed
    bool write_packet() {
        {
            // The mvx encoder sends SPS/PPS once and libavcodec gives no extradata (no sprop in the SDP): a viewer
            // joining later could never decode. Keep them and put them in front of every IDR that lacks them.
            const int nals = nal_types(pkt_->data, pkt_->size);
            if (n_logged_ < 3) {
                ++n_logged_;
                logf("info", "osd camera %s: packet %d bytes, NAL types mask 0x%x", cam_.c_str(), pkt_->size, nals);
            }
            if (nals & ((1 << 7) | (1 << 8))) hdr_ = param_sets(pkt_->data, pkt_->size);
            if (nals && !(nals & ~((1 << 7) | (1 << 8)))) {  // parameter sets alone
                av_packet_unref(pkt_);
                return true;
            }
            if ((nals & (1 << 5)) && !(nals & (1 << 7)) && !hdr_.empty()) {
                std::vector<uint8_t> d(hdr_);
                d.insert(d.end(), pkt_->data, pkt_->data + pkt_->size);
                if (av_grow_packet(pkt_, int(hdr_.size())) < 0) { av_packet_unref(pkt_); return true; }
                std::memcpy(pkt_->data, d.data(), d.size());
            }
            if (nals & (1 << 5)) pkt_->flags |= AV_PKT_FLAG_KEY;
            // the muxer wants strictly increasing dts
            if (pkt_->dts == AV_NOPTS_VALUE) pkt_->dts = pkt_->pts;
            if (pkt_->dts <= last_dts_) pkt_->dts = last_dts_ + 1;
            if (pkt_->pts < pkt_->dts) pkt_->pts = pkt_->dts;
            last_dts_ = pkt_->dts;
            av_packet_rescale_ts(pkt_, AVRational{1, 1000}, fc_->streams[0]->time_base);
            pkt_->stream_index = 0;
            if (const int we = av_interleaved_write_frame(fc_, pkt_); we < 0) {
                char eb[AV_ERROR_MAX_STRING_SIZE] = {0};
                av_strerror(we, eb, sizeof eb);
                logf("warn", "osd camera %s: RTSP send failed (%s), reconnecting", cam_.c_str(), eb);
                close();
                return false;
            }
            ++packets_;
        }
        return true;
    }
    AVFormatContext* fc_ = nullptr;
    AVCodecContext* cc_ = nullptr;
    static constexpr int kRing = 8;
    AVFrame* ring_[kRing] = {};
    int ring_i_ = 0;
    AVFrame* frm_ = nullptr;
    AVPacket* pkt_ = nullptr;
#else
    int enc_fd() const { return -1; }
    void close() {}
    void frame(Item&) {}
    void packets() {}
#endif
    mvx::Encoder enc_;
    bool direct_ = false;     // this session encodes through mvx.hpp (else libavcodec)
    bool direct_ok_ = true;   // cleared when the direct encoder could not open (sticky)
    bool opened_ = false;     // encoder + RTSP session are up

    std::string cam_, url_;
    std::vector<uint8_t> hdr_;  // the stream's SPS + PPS (Annex B)
    std::vector<uint8_t> small_;  // RGB at the output size (cfg().height)
    long long n_sent_ = 0;
    int n_logged_ = 0;
    std::mutex mu_;
    std::deque<Item> q_;
    bool stop_ = false;
    int w_ = 0, h_ = 0;
    int64_t pts0_ = -1, last_pts_ = -1, last_dts_ = -1;
    double retry_at_ = 0, next_t_ = 0;
    int gop_ = cfg().fps > 0 ? std::max(2, int(std::lround(2 * cfg().fps))) : 40;  // 2 s
    long long frames_ = 0, packets_ = 0;
    std::atomic<long long> dropped_{0};
    double draw_ms_ = 0, enc_ms_ = 0;
    int evfd_ = -1;
    std::thread th_;  // last: starts after every member above exists
};

std::mutex g_outs_mu;
std::map<std::string, std::unique_ptr<OsdOut>> g_outs;
std::atomic<bool> g_osd_stopped{false};

}  // namespace

#ifdef AIBOX_HAVE_LIBAV
bool osd_built() { return true; }
#else
bool osd_built() { return false; }
#endif

bool osd_enabled(const std::string& cam) { return osd_built() && !g_osd_stopped && cfg().on(cam); }

void osd_frame(const std::string& cam, const FramePtr& fr, int sw, int sh, std::vector<OsdBox> boxes) {
    OsdOut* out = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_outs_mu);
        if (g_osd_stopped) return;
        auto& p = g_outs[cam];
        if (!p) p = std::make_unique<OsdOut>(cam);
        out = p.get();
    }
    out->push(fr, sw, sh, std::move(boxes));
}

void osd_note(const json& j) {
    if (!cfg().any()) return;
    auto t = j.find("t");
    if (t == j.end() || *t != "attr" || j.value("kind", "") != "plate") return;
    const std::string cam = j.contains("cam") && j["cam"].is_string() ? j["cam"].get<std::string>() : "";
    if (!cfg().on(cam)) return;
    const std::string text = j.value("text", "");
    if (text.empty()) return;
    const double now = mono_ms();
    std::lock_guard<std::mutex> lk(g_notes_mu);
    g_notes[note_key(cam, j.value("track", 0))] = {text, now};
    if (g_notes.size() > 512)
        for (auto it = g_notes.begin(); it != g_notes.end();)
            it = now - it->second.t > 120000 ? g_notes.erase(it) : std::next(it);
}

void osd_stop() {
    std::map<std::string, std::unique_ptr<OsdOut>> outs;
    {
        std::lock_guard<std::mutex> lk(g_outs_mu);
        g_osd_stopped = true;
        outs.swap(g_outs);
    }
    outs.clear();  // joins the threads
}

}  // namespace aibox
