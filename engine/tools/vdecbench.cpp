// vdecbench — N parallel in-process VPU decode sessions (libavcodec *_v4l2m2m, as engine/src/vdec.cpp) of one file,
// to measure memory per session and decode throughput for a capture format / buffer count / DSL size.
//
//   vdecbench <file> <sessions> [--fmt rgb24|nv12] [--cap 12] [--out 6] [--dsl WxH] [--fps 15] [--secs 30] [--copy]
//
// --fps paces each session to real time (0 = as fast as possible). --copy memcpy's every frame into a heap buffer
// (as the engine's frame pool). Prints MemAvailable drop, process RSS and decoded fps per session.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/log.h>
#include <libavutil/pixdesc.h>
}

static long meminfo_kb(const char* key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    char line[256];
    long v = -1;
    while (f && std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, std::strlen(key))) { std::sscanf(line + std::strlen(key), ": %ld", &v); break; }
    if (f) std::fclose(f);
    return v;
}
static long rss_kb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    while (f && std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, "VmRSS:", 6)) { std::sscanf(line + 6, "%ld", &v); break; }
    if (f) std::fclose(f);
    return v;
}
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Opt {
    std::string file, fmt = "rgb24";
    int cap = 12, out = 6, dslw = 0, dslh = 0, secs = 30;
    double fps = 15;
    bool copy = false;
    std::string dump;
    int dump_at = 30;
};

static std::atomic<bool> g_stop{false};
static std::atomic<int> g_ready{0}, g_failed{0};

static void session(const Opt& o, int idx, std::atomic<long>* frames, std::string* info) {
    AVFormatContext* fc = nullptr;
    if (avformat_open_input(&fc, o.file.c_str(), nullptr, nullptr) < 0) { ++g_failed; return; }
    avformat_find_stream_info(fc, nullptr);
    int si = av_find_best_stream(fc, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    AVStream* st = fc->streams[si];
    std::string dn = std::string(avcodec_get_name(st->codecpar->codec_id)) + "_v4l2m2m";
    const AVCodec* codec = avcodec_find_decoder_by_name(dn.c_str());
    AVCodecContext* cc = avcodec_alloc_context3(codec);
    avcodec_parameters_to_context(cc, st->codecpar);
    cc->pix_fmt = o.fmt == "nv12" ? AV_PIX_FMT_NV12 : AV_PIX_FMT_RGB24;
    cc->flags |= AV_CODEC_FLAG_LOW_DELAY;
    AVDictionary* opt = nullptr;
    av_dict_set_int(&opt, "num_capture_buffers", o.cap, 0);
    av_dict_set_int(&opt, "num_output_buffers", o.out, 0);
    if (o.dslw > 0) { av_dict_set_int(&opt, "dslw", o.dslw, 0); av_dict_set_int(&opt, "dslh", o.dslh, 0); }
    if (avcodec_open2(cc, codec, &opt) < 0) { ++g_failed; std::fprintf(stderr, "s%d: open failed\n", idx); return; }
    av_dict_free(&opt);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* f = av_frame_alloc();
    std::vector<uint8_t> pool;
    const double tb = av_q2d(st->time_base);
    double t0 = now_s(), pts0 = -1, loop_off = 0, last_pts = 0;
    bool first = true;
    while (!g_stop) {
        int r = av_read_frame(fc, pkt);
        if (r < 0) {  // loop the file
            av_seek_frame(fc, si, 0, AVSEEK_FLAG_BACKWARD);
            loop_off = last_pts + 0.07;
            continue;
        }
        if (pkt->stream_index != si) { av_packet_unref(pkt); continue; }
        if (o.fps > 0 && pkt->pts != AV_NOPTS_VALUE) {  // real-time pacing on the stream clock
            double p = pkt->pts * tb + loop_off;
            last_pts = p;
            if (pts0 < 0) pts0 = p;
            double wait = (p - pts0) - (now_s() - t0);
            if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
        }
        while (avcodec_send_packet(cc, pkt) == AVERROR(EAGAIN)) {
            if (avcodec_receive_frame(cc, f) == 0) { ++*frames; av_frame_unref(f); }
        }
        av_packet_unref(pkt);
        while (avcodec_receive_frame(cc, f) == 0) {
            if (first) {
                first = false;
                char b[160];
                std::snprintf(b, sizeof b, "%s %dx%d linesize %d", av_get_pix_fmt_name(AVPixelFormat(f->format)),
                              f->width, f->height, f->linesize[0]);
                *info = b;
                ++g_ready;
            }
            if (!o.dump.empty() && idx == 0 && *frames == o.dump_at) {  // raw frame (tight planes) to a file
                FILE* df = std::fopen(o.dump.c_str(), "wb");
                const bool nv = f->format == AV_PIX_FMT_NV12;
                for (int y = 0; y < f->height; ++y) std::fwrite(f->data[0] + size_t(f->linesize[0]) * y, 1, size_t(f->width) * (nv ? 1 : 3), df);
                if (nv) for (int y = 0; y < f->height / 2; ++y) std::fwrite(f->data[1] + size_t(f->linesize[1]) * y, 1, size_t(f->width), df);
                std::fclose(df);
            }
            if (o.copy) {
                size_t n = 0;
                for (int p = 0; p < 4 && f->buf[p]; ++p) n += f->buf[p]->size;
                pool.resize(n);
                size_t off = 0;
                for (int p = 0; p < 4 && f->buf[p]; ++p) { std::memcpy(pool.data() + off, f->buf[p]->data, f->buf[p]->size); off += f->buf[p]->size; }
            }
            ++*frames;
            av_frame_unref(f);
        }
    }
    av_frame_free(&f);
    av_packet_free(&pkt);
    avcodec_free_context(&cc);
    avformat_close_input(&fc);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: vdecbench <file> <n> [--fmt rgb24|nv12] [--cap 12] [--out 6] [--dsl WxH] [--fps 15] [--secs 30] [--copy]\n"); return 2; }
    av_log_set_level(AV_LOG_ERROR);
    Opt o;
    o.file = argv[1];
    int n = std::atoi(argv[2]);
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--fmt") o.fmt = next();
        else if (a == "--cap") o.cap = std::stoi(next());
        else if (a == "--out") o.out = std::stoi(next());
        else if (a == "--dsl") std::sscanf(next().c_str(), "%dx%d", &o.dslw, &o.dslh);
        else if (a == "--fps") o.fps = std::stod(next());
        else if (a == "--secs") o.secs = std::stoi(next());
        else if (a == "--copy") o.copy = true;
        else if (a == "--dump") o.dump = next();
    }
    long avail0 = meminfo_kb("MemAvailable"), rss0 = rss_kb();
    std::vector<std::atomic<long>> frames(n);
    std::vector<std::string> info(n);
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i) {
        th.emplace_back(session, std::cref(o), i, &frames[i], &info[i]);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));  // staggered start, as the engine
    }
    double tw = now_s();
    while (g_ready + g_failed < n && now_s() - tw < 20) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::this_thread::sleep_for(std::chrono::seconds(3));
    long f0 = 0;
    for (auto& x : frames) f0 += x;
    double t0 = now_s();
    long avail_min = meminfo_kb("MemAvailable"), rss_max = rss_kb();
    while (now_s() - t0 < o.secs) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        avail_min = std::min(avail_min, meminfo_kb("MemAvailable"));
        rss_max = std::max(rss_max, rss_kb());
    }
    long f1 = 0, fmin = -1;
    double dt = now_s() - t0;
    for (auto& x : frames) f1 += x;
    std::vector<long> snap(n);
    g_stop = true;
    for (auto& t : th) t.join();
    long used = avail0 - avail_min;
    std::printf("fmt=%s cap=%d out=%d dsl=%dx%d fps=%g copy=%d sessions=%d ok=%d failed=%d | %s\n", o.fmt.c_str(), o.cap,
                o.out, o.dslw, o.dslh, o.fps, o.copy, n, int(g_ready), int(g_failed), info[0].c_str());
    std::printf("  decode %.1f fps total, %.1f per session | MemAvailable -%ld MB (%.1f MB/session) | RSS %ld MB (%.1f MB/session)\n",
                (f1 - f0) / dt, (f1 - f0) / dt / std::max(1, n), used / 1024, used / 1024.0 / std::max(1, n),
                rss_max / 1024, (rss_max - rss0) / 1024.0 / std::max(1, n));
    (void)fmin;
    return 0;
}
