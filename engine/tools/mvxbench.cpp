// VPU capacity bench on the direct V4L2 layer (engine/src/mvx.cpp): N decoders and M encoders in ONE process, one
// thread per session as in the engine, each paced at --fps with no catching up. Decoders loop an Annex B H.264 file;
// encoder i encodes decoder i's latest picture (two copies per picture, as the engine: VPU -> frame, frame -> encoder).
//   g++ -O2 -std=c++17 -pthread -I engine/src engine/tools/mvxbench.cpp engine/src/mvx.cpp -o mvxbench
//   mvxbench --clip cam.h264 --dec 20 --enc 20 --fps 15 --secs 30 [--dump out.h264] [--reorder 0] [--extra 1]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mvx.hpp"

using namespace aibox;

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void sleep_until_ms(double t) {
    const double d = t - now_ms();
    if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(d));
}

// Annex B -> access units (a new one at the first slice with first_mb_in_slice == 0, or at AUD/SPS/PPS/SEI after a slice)
std::vector<std::vector<uint8_t>> split_aus(const std::vector<uint8_t>& s, bool hevc) {
    std::vector<size_t> starts;
    for (size_t i = 0; i + 3 < s.size(); ++i)
        if (s[i] == 0 && s[i + 1] == 0 && s[i + 2] == 1) { starts.push_back(i > 0 && s[i - 1] == 0 ? i - 1 : i); i += 2; }
    std::vector<std::vector<uint8_t>> aus;
    std::vector<uint8_t> cur;
    bool vcl = false;
    for (size_t k = 0; k < starts.size(); ++k) {
        const size_t a = starts[k], e = k + 1 < starts.size() ? starts[k + 1] : s.size();
        const size_t h = a + (s[a + 2] == 1 ? 3 : 4);
        if (h + 1 >= e) continue;
        if (hevc && h + 2 >= e) continue;
        const int t = hevc ? (s[h] >> 1) & 0x3f : s[h] & 0x1f;
        const bool is_vcl = hevc ? t < 32 : (t == 1 || t == 5);
        const bool first_slice = is_vcl && ((hevc ? s[h + 2] : s[h + 1]) & 0x80);
        const bool suffix = hevc && (t == 40 || t == 36 || t == 37);  // suffix SEI, end of sequence / bitstream: same unit
        if (vcl && ((!is_vcl && !suffix) || first_slice)) { aus.push_back(std::move(cur)); cur.clear(); vcl = false; }
        cur.insert(cur.end(), s.begin() + long(a), s.begin() + long(e));
        vcl = vcl || is_vcl;
    }
    if (!cur.empty()) aus.push_back(std::move(cur));
    // start at the first unit that carries an SPS (a recording may begin in the middle of a GOP)
    size_t first = 0;
    for (; first < aus.size(); ++first) {
        const auto& u = aus[first];
        bool sps = false;
        for (size_t i = 0; i + 4 < u.size() && !sps; ++i) sps = u[i] == 0 && u[i + 1] == 0 && u[i + 2] == 1 && (hevc ? ((u[i + 3] >> 1) & 0x3f) == 33 : (u[i + 3] & 0x1f) == 7);
        if (sps) break;
    }
    if (first < aus.size()) aus.erase(aus.begin(), aus.begin() + long(first));
    return aus;
}

struct Stat {
    std::mutex mu;
    long n = 0;
    std::vector<double> lat;
    void add(double l) { std::lock_guard<std::mutex> lk(mu); ++n; lat.push_back(l); }
    void take(long& n_out, std::vector<double>& l_out) { std::lock_guard<std::mutex> lk(mu); n_out = n; n = 0; l_out.swap(lat); lat.clear(); }
};

struct Latest {  // decoder i's newest picture, for encoder i
    std::mutex mu;
    std::vector<uint8_t> nv12;
    int w = 0, h = 0;
    long seq = 0;
};

struct Args {
    std::string clip, dump;
    int dec = 1, enc = 0, fps = 15, secs = 20, reorder = -1, extra = 1, in_bufs = 2, enc_in = 0, kbps = 4000, verbose = 0;
    int in_kb = 768;
    bool hevc = false;
    int dec_prio = -1, enc_prio = -1, dec_job = -1, enc_job = -1, enc_fps = 0, enc_h = 0;
    int enc_batch = 1, dec_batch = 1;  // pictures / access units handed to the VPU together (one activation)
};

std::atomic<bool> g_stop{false};
std::atomic<int> g_fail{0};

void dec_thread(int id, const Args& a, const std::vector<std::vector<uint8_t>>& aus, Stat& st, Latest* latest) {
    mvx::Decoder d;
    mvx::DecCfg c;
    c.reorder = a.reorder;
    c.hevc = a.hevc;
    c.extra = a.extra;
    c.in_bufs = a.in_bufs;
    c.in_size = size_t(a.in_kb) << 10;
    c.priority = a.dec_prio;
    c.job_frames = a.dec_job;
    std::string err;
    if (!d.open(c, &err)) { std::fprintf(stderr, "dec %d: open failed: %s\n", id, err.c_str()); ++g_fail; return; }
    std::deque<std::pair<int64_t, double>> sent;
    const double period = a.fps > 0 ? 1000.0 / a.fps : 0;  // 0: flat out
    double next = now_ms() + (id % 16) * period / 16;  // sessions spread over one frame period, like real cameras
    int64_t n = 0;
    bool told = false;
    auto drain = [&] {
        mvx::DecFrame f;
        for (;;) {
            const int r = d.recv(f);
            if (r < 0) return false;
            if (r == 0) return true;
            const double t = now_ms();
            double l = -1;
            while (!sent.empty() && sent.front().first <= f.pts) { if (sent.front().first == f.pts) l = t - sent.front().second; sent.pop_front(); }
            st.add(l);
            if (!told && (id == 0 || a.verbose)) {
                told = true;
                std::fprintf(stderr, "dec %d: %s, first picture used %zu flags 0x%x after %lld units, %d reconfig\n", id,
                             d.info().c_str(), f.used, f.flags, (long long)n, d.reconfigs());
            }
            if (latest) {
                std::lock_guard<std::mutex> lk(latest->mu);
                latest->nv12.resize(size_t(f.w) * f.h * 3 / 2);
                uint8_t* o = latest->nv12.data();
                for (int y = 0; y < f.h; ++y) std::memcpy(o + size_t(y) * f.w, f.data + size_t(y) * f.stride, size_t(f.w));
                o += size_t(f.w) * f.h;
                for (int y = 0; y < f.h / 2; ++y) std::memcpy(o + size_t(y) * f.w, f.uv + size_t(y) * f.stride, size_t(f.w));
                latest->w = f.w;
                latest->h = f.h;
                ++latest->seq;
            }
            d.release(f);
        }
    };
    while (!g_stop) {
        // wait for this frame's slot, taking pictures out as they come
        for (;;) {
            const double left = next - now_ms();
            if (left <= 0) break;
            if (d.wait(int(std::min(left, 50.0)) + 1, false) && !drain()) { ++g_fail; return; }
        }
        ++n;
        if (n % a.dec_batch == 0)
            for (int64_t m = n - a.dec_batch; m < n && !g_stop; ++m) {
                const auto& au = aus[size_t(m) % aus.size()];
                const int64_t pts = m * 1000;
                for (;;) {
                    const int r = d.send(au.data(), au.size(), pts);
                    if (r == 0) { sent.emplace_back(pts, now_ms() - double(n - 1 - m) * period); break; }  // latency from its due time
                    if (r < 0) { std::fprintf(stderr, "dec %d: send failed (unit %zu bytes)\n", id, au.size()); ++g_fail; return; }
                    d.wait(100, true);
                    if (!drain()) { ++g_fail; return; }
                    if (g_stop) break;
                }
            }
        if (!drain()) { ++g_fail; return; }
        next += period;
        const double t = now_ms();
        if (t > next + period || period == 0) next = t;  // behind: no catching up
    }
}

void enc_thread(int id, const Args& a, Stat& st, Latest* latest, std::ofstream* dump) {
    // wait for the source size
    int w = 1920, h = 1080;
    if (latest) {
        for (int i = 0; i < 500 && !g_stop; ++i) {
            { std::lock_guard<std::mutex> lk(latest->mu); if (latest->seq > 0) { w = latest->w; h = latest->h; break; } }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    const int sw = w;  // the source picture's row length
    if (a.enc_h > 0 && a.enc_h < h) { w = (w * a.enc_h / h) & ~1; h = a.enc_h & ~1; }
    mvx::Encoder e;
    mvx::EncCfg c;
    c.w = w;
    c.h = h;
    const int efps = a.enc_fps > 0 ? a.enc_fps : a.fps;
    c.fps = efps > 0 ? efps : 15;
    c.kbps = a.kbps;
    c.gop = c.fps * 2;
    c.in_bufs = a.enc_in;
    c.priority = a.enc_prio;
    c.job_frames = a.enc_job;
    std::string err;
    if (!e.open(c, &err)) { std::fprintf(stderr, "enc %d: open failed: %s\n", id, err.c_str()); ++g_fail; return; }
    if (id == 0 || a.verbose) std::fprintf(stderr, "enc %d: %s\n", id, e.info().c_str());
    std::deque<std::pair<int64_t, double>> sent;
    const double period = efps > 0 ? 1000.0 / efps : 0;
    double next = now_ms() + (id % 16) * period / 16;
    int64_t n = 0;
    long skipped = 0;
    int shown = 0;
    std::vector<std::pair<mvx::EncPicture, int64_t>> held;
    auto drain = [&] {
        mvx::EncPacket k;
        for (;;) {
            const int r = e.recv(k);
            if (r < 0) return false;
            if (r == 0) return true;
            const double t = now_ms();
            double l = -1;
            while (!sent.empty() && sent.front().first <= k.pts) { if (sent.front().first == k.pts) l = t - sent.front().second; sent.pop_front(); }
            if (shown < 4 && (id == 0 || a.verbose)) {
                ++shown;
                std::fprintf(stderr, "enc %d: packet %zu bytes pts %lld flags 0x%x nal 0x%02x\n", id, k.size, (long long)k.pts, k.flags,
                             k.size > 4 ? k.data[4] : 0);
            }
            if (k.size > 64 || l >= 0) st.add(l);  // parameter sets alone are not a picture
            if (dump) dump->write(reinterpret_cast<const char*>(k.data), long(k.size));
            e.release(k);
        }
    };
    while (!g_stop) {
        for (;;) {
            const double left = next - now_ms();
            if (left <= 0) break;
            if (e.wait(int(std::min(left, 50.0)) + 1, false) && !drain()) { ++g_fail; return; }
        }
        mvx::EncPicture p;
        if (period == 0)  // flat out: wait for a free picture buffer
            while (!g_stop && !e.picture(p)) { e.wait(100, true); if (!drain()) { ++g_fail; return; } }
        if (g_stop) break;
        if (period > 0 && !e.picture(p)) {
            ++skipped;  // every picture buffer is inside the VPU: this frame is dropped (as the engine would)
        } else {
            if (latest) {
                std::lock_guard<std::mutex> lk(latest->mu);
                const uint8_t* s = latest->nv12.data();
                const uint8_t* suv = s + size_t(sw) * size_t(latest->h);
                for (int y = 0; y < h; ++y) std::memcpy(p.y + size_t(y) * p.stride, s + size_t(y) * sw, size_t(w));
                for (int y = 0; y < h / 2; ++y) std::memcpy(p.uv + size_t(y) * p.stride, suv + size_t(y) * sw, size_t(w));
            } else {  // a moving pattern
                for (int y = 0; y < h; ++y) std::memset(p.y + size_t(y) * p.stride, int((y + n * 4) & 0xff), size_t(w));
                std::memset(p.uv, 128, size_t(p.stride) * h / 2);
            }
            const int64_t pts = n * 1000;
            e.hold(p);
            held.emplace_back(p, pts);
            sent.emplace_back(pts, now_ms());
            if (int(held.size()) >= a.enc_batch) {
                for (auto& hp : held)
                    if (!e.submit(hp.first, hp.second, (hp.second / 1000) % (c.fps * 2) == 0)) { std::fprintf(stderr, "enc %d: submit failed\n", id); ++g_fail; return; }
                held.clear();
            }
        }
        ++n;
        if (!drain()) { ++g_fail; return; }
        next += period;
        const double t = now_ms();
        if (t > next + period || period == 0) next = t;
    }
    if (skipped && (id == 0 || a.verbose)) std::fprintf(stderr, "enc %d: %ld frames skipped (no free picture buffer)\n", id, skipped);
}

long mem_available_mb() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    long v;
    std::string unit;
    while (f >> k >> v >> unit)
        if (k == "MemAvailable:") return v / 1024;
    return -1;
}

void summarize(const char* what, std::vector<std::unique_ptr<Stat>>& sts, double secs) {
    if (sts.empty()) return;
    std::vector<double> all;
    double total = 0, lo = 1e9, hi = 0;
    for (auto& s : sts) {
        long n;
        std::vector<double> l;
        s->take(n, l);
        const double fps = double(n) / secs;
        total += fps;
        lo = std::min(lo, fps);
        hi = std::max(hi, fps);
        for (double x : l) if (x >= 0) all.push_back(x);
    }
    std::sort(all.begin(), all.end());
    const auto q = [&](double p) { return all.empty() ? -1.0 : all[std::min(all.size() - 1, size_t(p * double(all.size())))]; };
    std::printf("  %s: total %.1f fps, per session %.1f..%.1f, latency p50 %.0f p90 %.0f max %.0f ms\n", what, total, lo, hi, q(0.5),
                q(0.9), all.empty() ? -1.0 : all.back());
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        const auto v = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "--clip") a.clip = v();
        else if (k == "--dump") a.dump = v();
        else if (k == "--dec") a.dec = std::atoi(v());
        else if (k == "--enc") a.enc = std::atoi(v());
        else if (k == "--fps") a.fps = std::atoi(v());
        else if (k == "--secs") a.secs = std::atoi(v());
        else if (k == "--reorder") a.reorder = std::atoi(v());
        else if (k == "--extra") a.extra = std::atoi(v());
        else if (k == "--in-bufs") a.in_bufs = std::atoi(v());
        else if (k == "--in-kb") a.in_kb = std::atoi(v());
        else if (k == "--enc-in") a.enc_in = std::atoi(v());
        else if (k == "--kbps") a.kbps = std::atoi(v());
        else if (k == "--dec-prio") a.dec_prio = std::atoi(v());
        else if (k == "--enc-prio") a.enc_prio = std::atoi(v());
        else if (k == "--dec-job") a.dec_job = std::atoi(v());
        else if (k == "--enc-job") a.enc_job = std::atoi(v());
        else if (k == "--enc-fps") a.enc_fps = std::atoi(v());
        else if (k == "--enc-h") a.enc_h = std::atoi(v());
        else if (k == "--enc-batch") a.enc_batch = std::max(1, std::atoi(v()));
        else if (k == "--dec-batch") a.dec_batch = std::max(1, std::atoi(v()));
        else if (k == "-v") a.verbose = 1;
        else if (k == "--hevc") a.hevc = true;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    std::vector<std::vector<uint8_t>> aus;
    if (a.dec > 0) {
        std::ifstream f(a.clip, std::ios::binary);
        std::vector<uint8_t> s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        aus = split_aus(s, a.hevc);
        size_t big = 0;
        for (auto& u : aus) big = std::max(big, u.size());
        std::fprintf(stderr, "clip: %zu bytes, %zu access units, largest %zu bytes\n", s.size(), aus.size(), big);
        if (aus.size() < 2) return 2;
    }
    const long mem0 = mem_available_mb();
    std::vector<std::unique_ptr<Stat>> ds, es;
    std::vector<std::unique_ptr<Latest>> latest;
    std::vector<std::thread> th;
    std::ofstream dump;
    if (!a.dump.empty()) dump.open(a.dump, std::ios::binary);
    for (int i = 0; i < a.dec; ++i) {
        ds.push_back(std::make_unique<Stat>());
        latest.push_back(std::make_unique<Latest>());
    }
    for (int i = 0; i < a.dec; ++i) th.emplace_back(dec_thread, i, std::cref(a), std::cref(aus), std::ref(*ds[size_t(i)]), latest[size_t(i)].get());
    for (int i = 0; i < a.enc; ++i) {
        es.push_back(std::make_unique<Stat>());
        th.emplace_back(enc_thread, i, std::cref(a), std::ref(*es[size_t(i)]), a.dec > 0 ? latest[size_t(i % a.dec)].get() : nullptr,
                        i == 0 && dump.is_open() ? &dump : nullptr);
    }
    const double t0 = now_ms();
    double last = t0;
    for (int tick = 5; tick <= a.secs && g_fail == 0; tick += 5) {
        sleep_until_ms(t0 + tick * 1000.0);
        const double t = now_ms();
        std::printf("t=%ds MemAvailable %ld MB (start %ld)\n", tick, mem_available_mb(), mem0);
        summarize("decode", ds, (t - last) / 1000.0);
        summarize("encode", es, (t - last) / 1000.0);
        std::fflush(stdout);
        last = t;
    }
    g_stop = true;
    for (auto& t : th) t.join();
    return g_fail ? 1 : 0;
}
