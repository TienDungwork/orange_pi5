#include "camera.hpp"
#include "lazybuf.hpp"
#include "image.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <set>
#include <sys/wait.h>
#include <unistd.h>

namespace aibox {

static std::string shell_quote(const std::string& s) {  // for use inside '...'
    std::string r;
    for (char ch : s) { if (ch == '\'') r += "'\\''"; else r += ch; }
    return r;
}

// Major version of the installed ffmpeg, detected once ("ffmpeg version 4.4.2-0ubuntu..." / "n6.1" / git "N-..."
// builds count as new). Unknown -> 5.
int ffmpeg_major() {
    static const int v = [] {
        int major = 5;
        FILE* f = popen("ffmpeg -hide_banner -version 2>/dev/null", "r");
        if (!f) return major;
        char line[256] = "";
        if (std::fgets(line, sizeof line, f)) {
            const char* p = std::strstr(line, "version ");
            if (p) {
                p += 8;
                if (*p == 'n') ++p;
                if (std::isdigit((unsigned char)*p)) major = std::atoi(p);
            }
        }
        pclose(f);
        logf("info", "ffmpeg major version %d (rtsp socket timeout option %s)", major, major < 5 ? "-stimeout" : "-timeout");
        return major;
    }();
    return v;
}

void emit_camstate(Camera& c, bool up) {
    c.reported = up ? 1 : 0;
    emit({{"t", "camstate"}, {"cam", c.id}, {"up", up}, {"restarts", (unsigned long long)c.restarts.load()}});
}

// ------------------------------------------------------------------ skip_crop
void Camera::set_skip_tracks(const std::string& cls, std::vector<int> tracks) {
    std::lock_guard<std::mutex> lk(skip_mu_);
    skip_[cls] = std::set<int>(tracks.begin(), tracks.end());
}

bool Camera::skip_track(const std::string& cls, int track) const {
    std::lock_guard<std::mutex> lk(skip_mu_);
    auto it = skip_.find(cls);
    return it != skip_.end() && it->second.count(track);
}

void Camera::set_only_tracks(const std::string& cls, bool all, std::vector<int> tracks) {
    std::lock_guard<std::mutex> lk(skip_mu_);
    if (all) only_.erase(cls);
    else only_[cls] = std::set<int>(tracks.begin(), tracks.end());
}

bool Camera::crop_allowed(const std::string& cls, int track) const {
    std::lock_guard<std::mutex> lk(skip_mu_);
    auto it = only_.find(cls);
    return it == only_.end() || it->second.count(track);
}

// ------------------------------------------------------------------ frame
void Frame::region_rgb(int sw, int sh, int x0, int y0, int w, int h, std::vector<uint8_t>& out) const {
    if (nv12) copy_region_nv12(px(), sw, sh, x0, y0, w, h, out);
    else copy_region_rgb(px(), sw, x0, y0, w, h, out);
}

const uint8_t* Frame::rgb(int sw, int sh, std::vector<uint8_t>& tmp) const {
    if (!nv12) return px();
    tmp.resize(size_t(sw) * sh * 3);
    nv12_to_rgb(px(), sw, sh, 0, 0, sw, sh, tmp.data(), sw * 3);
    return tmp.data();
}

void Frame::resize_to_rgb(int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh) const {
    if (nv12) resize_nv12_rgb(px(), sw, sh, dst, dst_stride, dw, dh);
    else resize_rgb(px(), sw, sh, dst, dst_stride, dw, dh);
}

// ------------------------------------------------------------------ camera
Camera::Camera(std::string i, Decode d, const Options& o, FrameSink* sink)
    : id(std::move(i)), req(d), dec(std::move(d)), o_(o), sink_(sink) {
    pool_ = std::make_shared<Pool>();
    // FIFO + writing + latest + frames in flight (gather/NPU/post); allocated lazily, reused (no malloc churn).
    // Bounded by --pool-mb once the decoded size is known (resolve).
    pool_->max = pool_max_frames(o.queue_depth, 0, 0);
    cfg_ = std::make_shared<CamConfig>();
    if (req.w > 0 && req.h > 0 && !req.codec.empty()) resolve(req.codec, req.w, req.h);
}

// Fix codec and size (before the first start; never changes afterwards).
bool Camera::resolve(const std::string& codec, int w, int h) {
    dec.codec = codec.empty() ? "h264" : codec;
    dec.w = w;
    dec.h = h;
    // a camera's snap request raises the engine bound, never lowers it (core asks HD for plate rules: on RK3588 the
    // 2K frame itself is kept for them)
    const int bw = std::max(req.snap_w, o_.snap_w), bh = std::max(req.snap_h, o_.snap_h);
    const double s = std::min({double(bw) / dec.w, double(bh) / dec.h, 1.0});
    // RK3588: snapshot width a multiple of 16 when scaled (2688x1520 -> 1904x1076, not 1910x1080): RGA3 writes
    // rows of a 16-pixel stride, so any other RGB width costs a CPU row copy of every frame and NV12 needs it
    // (vdec.cpp): 14 x 2K cameras @ 20 fps at 1904 RGB went 167 -> 209 vehicle frames/s, CPU 76 -> 49 % (2026-11-24)
    if (s < 1.0 && dec.w * s >= 16) {
        sw = int(dec.w * s) / 16 * 16;
        sh = std::max(2, int(std::lround(double(dec.h) * sw / dec.w / 2)) * 2);
    } else {
        sw = std::max(2, int(std::lround(dec.w * s / 2)) * 2);
        sh = std::max(2, int(std::lround(dec.h * s / 2)) * 2);
    }
    snap_bytes_ = nv12_now() ? nv12_bytes(sw, sh) : size_t(sw) * sh * 3;
    {
        std::lock_guard<std::mutex> g(pool_->mu);
        pool_->max = pool_max_frames(o_.queue_depth, snap_bytes_, o_.pool_mb);
    }
    resolved = true;
    return true;
}

void Camera::start_probe() {
    std::lock_guard<std::mutex> ctl(ctl_mu_);
    if (removed || probing || resolved) return;
    if (prober_.joinable()) prober_.join();  // previous (finished) attempt
    probing = true;
    prober_ = std::thread([this] { probe_loop(); });
}

// MPP + RGA take any size (vdec.cpp stages non-16-aligned snapshot widths, at a CPU copy per frame; resolve()
// keeps scaled widths 16-aligned), so every stream decodes in process
// unless it failed once (inproc_ok_).
bool Camera::inproc_now() const {
    // RK3588: MPP + RGA take any capture width (no 64-pixel rule as on the CIX VPU); frames are NV12 (vpu_nv12,
    // RGA copy out of MPP's buffer) when the snapshot width is a multiple of 16, else RGB.
    return !o_.sw_decode && o_.inproc_decode && inproc_decode_built() && inproc_ok_;
}

// NV12 frames need a 16-pixel aligned width (RGA3 NV12 output stride = frame width, image.hpp layout)
bool Camera::nv12_now() const { return o_.vpu_nv12 && nv12_ok_ && sw % 16 == 0 && sh % 2 == 0 && inproc_now(); }

const char* Camera::decode_mode() const {
    if (software_decode()) return "cpu";
    return (running ? inproc_on_.load() : inproc_now()) ? "mpp" : "mpp+ffmpeg";
}

bool Camera::software_decode() const {
    if (o_.sw_decode) return true;
    // In-process VPU decode holds no frame back (decode latency p50 3.7 ms H.264 / 2.3 ms HEVC 1080p, vs 8.2 / 6.8 ms on
    // the CPU, at ~1/10 of the CPU): the low-fps software rule below only applies to the 2-stage ffmpeg pipeline,
    // whose VPU stage held about one extra frame.
    if (inproc_now()) return false;
    return o_.sw_max_fps > 0 && dec.codec == "h264" && dec.src_fps > 0 && dec.src_fps <= o_.sw_max_fps &&
           long(dec.w) * dec.h <= o_.sw_max_pixels;
}

// "25/1", "30000/1001" or "10" -> fps (0 when unknown)
static double parse_rate(const std::string& v) {
    const auto sl = v.find('/');
    const double num = std::atof(v.substr(0, sl).c_str());
    const double den = sl == std::string::npos ? 1.0 : std::atof(v.substr(sl + 1).c_str());
    return (num > 0 && den > 0 && num / den < 240) ? num / den : 0.0;
}

static std::string norm_codec(std::string c) {
    for (auto& ch : c) ch = char(std::tolower((unsigned char)ch));
    if (c == "h265" || c == "hevc") return "hevc";
    if (c == "h264" || c == "avc") return "h264";
    return c;
}

// ffprobe the source for codec/size (the runner's probe failed or was not done). Killed by stop().
void Camera::probe_loop() {
    const bool rtsp = dec.url.rfind("rtsp://", 0) == 0 || dec.url.rfind("rtsps://", 0) == 0;
    const std::string cmd = std::string("exec 2>/dev/null; timeout 10 ffprobe -v error ") +
                            (rtsp ? "-rtsp_transport tcp " : "") +
                            "-select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate -of default=nw=1 '" +
                            shell_quote(dec.url) + "'";
    std::string out;
    int p[2];
    bool started = false;
    {
        std::lock_guard<std::mutex> ctl(ctl_mu_);
        if (!removed && pipe(p) == 0) {
            probe_pid_ = fork();
            if (probe_pid_ == 0) {
                setsid();
                dup2(p[1], STDOUT_FILENO);
                int devnull = open("/dev/null", O_RDONLY);
                if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
                close(p[0]); close(p[1]);
                execl("/bin/bash", "bash", "-c", cmd.c_str(), (char*)nullptr);
                _exit(127);
            }
            close(p[1]);
            if (probe_pid_ < 0) close(p[0]);
            else started = true;
        }
    }
    if (started) {
        char buf[4096];
        ssize_t r;
        while ((r = ::read(p[0], buf, sizeof buf)) > 0 && out.size() < 65536) out.append(buf, size_t(r));
        close(p[0]);
        std::lock_guard<std::mutex> ctl(ctl_mu_);
        if (probe_pid_ > 0) { waitpid(probe_pid_, nullptr, 0); probe_pid_ = -1; }
    }
    std::string pc;
    int pw = 0, ph = 0;
    size_t pos = 0;
    while (pos < out.size()) {
        size_t e = out.find('\n', pos);
        if (e == std::string::npos) e = out.size();
        const std::string line = out.substr(pos, e - pos);
        pos = e + 1;
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "codec_name" && pc.empty()) pc = norm_codec(v);
        else if (k == "width" && !pw) pw = std::atoi(v.c_str());
        else if (k == "height" && !ph) ph = std::atoi(v.c_str());
        else if (k == "r_frame_rate" && dec.src_fps <= 0) dec.src_fps = parse_rate(v);
    }
    const int w = req.w > 0 ? req.w : pw, h = req.h > 0 ? req.h : ph;
    std::string codec = !req.codec.empty() ? req.codec : (pc.empty() ? "h264" : pc);  // unknown -> default h264
    if (removed) {
        probe_err = "removed";
        probe_fail = 1;
    } else if (w > 0 && h > 0 && (codec == "h264" || codec == "hevc")) {
        resolve(codec, w, h);
        logf("info", "camera %s probed: %s %dx%d %g fps -> decode %dx%d on %s%s", id.c_str(), codec.c_str(), w, h,
             dec.src_fps, sw, sh, software_decode() ? "CPU" : "VPU", pc.empty() ? " (codec not probed: default h264)" : "");
    } else {
        probe_err = out.empty() ? "ffprobe failed (no answer within 10 s)"
                                : (w > 0 && h > 0 ? "unsupported codec " + codec : "ffprobe gave no video size");
        probe_fail = 1;
    }
    probing = false;
}

Camera::~Camera() { retire(); }

std::shared_ptr<const CamConfig> Camera::config() const {
    std::lock_guard<std::mutex> g(mu_);
    return cfg_;
}
void Camera::set_config(std::shared_ptr<const CamConfig> c) {
    std::lock_guard<std::mutex> g(mu_);
    cfg_ = std::move(c);
}

void Camera::retire() { removed = true; stop(); }

void Camera::start() {
    std::lock_guard<std::mutex> ctl(ctl_mu_);
    if (removed || running || !resolved) return;
    const std::string url = shell_quote(dec.url);
    const bool rtsp = dec.url.rfind("rtsp://", 0) == 0 || dec.url.rfind("rtsps://", 0) == 0;
    // Non-RTSP sources (local files, tests only) are read in real time and looped.
    char input[2048];
    // ffmpeg < 5: RTSP "-timeout" means listen mode; the socket timeout is "-stimeout" (renamed in 5.0).
    if (rtsp) std::snprintf(input, sizeof input, "-rtsp_transport tcp %s 5000000 -i '%s'",
                            ffmpeg_major() < 5 ? "-stimeout" : "-timeout", url.c_str());
    else std::snprintf(input, sizeof input, "-re -stream_loop -1 -i '%s'", url.c_str());
    char cmd[3072];
    // fps cap (camera "fps"): drop frames in ffmpeg right after the VPU decode, before the CPU-heavy scale + RGB
    // conversion and the pipe copy (that was ~all of the per-camera CPU). Picks the first frame of each 1/fps slot of
    // the stream clock: no lookahead (unlike the fps filter), so it adds no latency.
    char sel[160] = "";
    // No cap when it is at (or above) the source rate: with jittery RTSP timestamps two frames often land in one
    // 1/fps slot and the select drops ~15 % of a 15 fps stream capped at 15.
    if (dec.fps > 0 && !(dec.src_fps > 0 && dec.fps >= dec.src_fps * 0.97))
        std::snprintf(sel, sizeof sel,
                      "select='isnan(prev_selected_t)+gt(floor(t*%g),floor(prev_selected_t*%g))',",
                      dec.fps, dec.fps);
    // Low latency: no input probing/buffering in the decoder stage (default probing alone added ~120 ms), and
    // the stages talk NUT (packetized) instead of a raw elementary stream, so stage 2 gets whole access units
    // instead of waiting for the next start code. Do not add "-flags low_delay" to stage 1 or
    // "-fflags nobuffer" to stage 2: with NUT either one stops 25 fps HEVC streams from decoding at all.
    // NUT without syncpoints: by default the NUT muxer records every syncpoint (one per ~32 KB, ~1 per 2K frame) in
    // an in-memory index that is only written at the end of a seekable file, and the NUT demuxer (stage 2, vdec.cpp)
    // keeps a tree of every syncpoint it reads. On an endless pipe both grow forever (~55 KB/min per 2K HEVC camera
    // in the stage-1 ffmpeg, about as much in the reader). The pipe never seeks or loses bytes, so drop them
    // ("none" is NUT version 4, hence -strict experimental).
#define NUT_OUT "-syncpoints none -strict experimental "
    const bool inproc = inproc_now();
    if (inproc) {
        // stage 1 only; MPP decode + RGA run in this process (vdec.cpp) and write RGB at sw x sh
        std::snprintf(cmd, sizeof cmd,
            "exec 2>/dev/null; ffmpeg -nostdin -loglevel error -fflags nobuffer "
            "%s -an "
            "-c:v copy -bsf:v %s_mp4toannexb,dump_extra=freq=keyframe -flush_packets 1 -f nut " NUT_OUT "-",
            input, dec.codec.c_str());
    } else if (!software_decode()) {
        std::snprintf(cmd, sizeof cmd,
            "exec 2>/dev/null; ffmpeg -nostdin -loglevel error -fflags nobuffer "
            "%s -an "
            "-c:v copy -bsf:v %s_mp4toannexb,dump_extra=freq=keyframe -flush_packets 1 -f nut " NUT_OUT "- | "
            "ffmpeg -nostdin -loglevel error -flags low_delay -probesize 32 -analyzeduration 0 "
            "-c:v %s_rkmpp "
            "-f nut -i - -fps_mode passthrough -filter_threads 1 -vf \"%sscale=%d:%d:flags=bilinear\" "
            "-pix_fmt rgb24 -f rawvideo -",
            input, dec.codec.c_str(), dec.codec.c_str(), sel, sw, sh);
    } else {
        // software decoder: --sw-decode (x86 tests) or a low-fps H.264 source. One decoder thread per camera (no
        // frame-threading delay); -vsync for ffmpeg 4.4 (Ubuntu 22.04), -fps_mode on 5+.
        std::snprintf(cmd, sizeof cmd,
            "exec 2>/dev/null; ffmpeg -nostdin -loglevel error -fflags nobuffer "
            "%s -an "
            "-c:v copy -bsf:v %s_mp4toannexb,dump_extra=freq=keyframe -flush_packets 1 -f nut " NUT_OUT "- | "
            "ffmpeg -nostdin -loglevel error -flags low_delay -probesize 32 -analyzeduration 0 "
            "-threads 1 -c:v %s "
            "-f nut -i - %s passthrough -filter_threads 1 -vf \"%sscale=%d:%d:flags=bilinear\" "
            "-pix_fmt rgb24 -f rawvideo -",
            input, dec.codec.c_str(), dec.codec.c_str(), ffmpeg_major() < 5 ? "-vsync" : "-fps_mode", sel, sw, sh);
    }
    int p[2];
    if (pipe(p) != 0) { logf("warn", "pipe failed for cam %s", id.c_str()); return; }
#ifdef F_SETPIPE_SZ
    fcntl(p[0], F_SETPIPE_SZ, inproc ? (1 << 18) : (1 << 20));
#endif
    pid_ = fork();
    if (pid_ == 0) {
        setsid();
        dup2(p[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
        close(p[0]); close(p[1]);
        execl("/bin/bash", "bash", "-c", cmd, (char*)nullptr);
        _exit(127);
    }
    close(p[1]);
    if (pid_ < 0) { close(p[0]); logf("warn", "fork failed for cam %s", id.c_str()); return; }
    fd_ = p[0];
    got_frame = false;
    started_at = mono_ms();
    last_frame = mono_ms();
    running = true;
    inproc_on_ = inproc;
    // frame format of this decoder run: the pool's free frames are resized on reuse (acquire)
    frame_nv12_ = inproc && nv12_now();
    snap_bytes_ = frame_nv12_ ? nv12_bytes(sw, sh) : size_t(sw) * sh * 3;
    {
        std::lock_guard<std::mutex> g(pool_->mu);
        pool_->max = pool_max_frames(o_.queue_depth, snap_bytes_, o_.pool_mb);
    }
    const int fd = fd_;
    if (inproc)
        reader_ = std::thread([this, fd] {
            const int r = vdec_loop(fd);
            if (r > 0) {
                if (r == 3) direct_ok_ = false;     // the direct V4L2 decoder failed: the next (re)start uses libavcodec
                else if (r == 2) nv12_ok_ = false;  // no NV12 at sw x sh: the next (re)start decodes to RGB in process
                else inproc_ok_ = false;            // no RGB from the VPU here: the next (re)start uses the ffmpeg pipeline
                last_frame = 0;  // let the watchdog restart it right away
                started_at = 0;
            }
        });
    else
        reader_ = std::thread([this, fd] { read_loop(fd); });
}

void Camera::stop() {
    std::thread prober;
    {
        std::lock_guard<std::mutex> ctl(ctl_mu_);
        if (pid_ > 0) { kill(-pid_, SIGKILL); waitpid(pid_, nullptr, 0); pid_ = -1; }
        if (fd_ >= 0) { close(fd_); fd_ = -1; }
        if (reader_.joinable()) reader_.join();
        running = false;
        if (removed) {
            if (probe_pid_ > 0) kill(-probe_pid_, SIGKILL);  // the probe thread reaps it
            prober = std::move(prober_);
        }
    }
    if (prober.joinable()) prober.join();
}

// The pool grows on demand up to max frames (~6.8 MB each at 1080p: snapshot + letterbox). A burst (NPU busy with
// crop batches, a slow post worker) used to leave every camera holding its high-water mark for good, so the engine's
// anonymous memory crept up by a frame every few minutes over hours. Once a minute, the idle frames above what the
// busiest of the last two minutes needed (+1 spare) are released (mmapped: back to the kernel at once; was one frame
// per minute, so a camera took 5+ minutes to come down from a burst; lazybuf.hpp pool_trim_count).
static constexpr double kPoolTrimWindowMs = 60000;

FramePtr Camera::acquire() {
    Frame* f = nullptr;
    std::vector<std::unique_ptr<Frame>> drop;  // released outside the lock
    {
        std::lock_guard<std::mutex> g(pool_->mu);
        Pool& p = *pool_;
        const double now = mono_ms();
        if (p.window_t <= 0) {
            p.window_t = now;
        } else if (now - p.window_t >= kPoolTrimWindowMs) {
            for (size_t n = pool_trim_count(p.all.size(), p.free.size(), p.peak, p.peak_prev); n > 0; --n) {
                Frame* victim = p.free.front();  // least recently used (free is used as a stack)
                p.free.erase(p.free.begin());
                for (auto it = p.all.begin(); it != p.all.end(); ++it)
                    if (it->get() == victim) { drop.push_back(std::move(*it)); p.all.erase(it); break; }
            }
            p.peak_prev = p.peak;
            p.peak = 0;
            p.window_t = now;
        }
        if (!p.free.empty()) { f = p.free.back(); p.free.pop_back(); }
        else if (p.all.size() < p.max) {
            p.all.push_back(std::make_unique<Frame>());
            f = p.all.back().get();
        }
        if (f) p.peak = std::max(p.peak, p.all.size() - p.free.size());
    }
    if (!f) return nullptr;
    // NV12 frames in a dma-buf (RGA / MPP JPEG by fd); 16 spare rows: hardware may read up to a 16-row aligned height
    const bool want_dma = frame_nv12_ && o_.dma_frames;
    const size_t dma_bytes = (snap_bytes_ + size_t(sw) * 16 + 4095) & ~size_t(4095);
    if (want_dma && (!f->dma || f->dma->size != dma_bytes)) {
        f->dma.reset();
        std::string err;
        f->dma = DmaBuf::alloc(dma_bytes, err);
        if (f->dma) std::vector<uint8_t>().swap(f->snap);
        else if (!dma_warned_.exchange(true))
            logf("warn", "camera %s: %s, NV12 frames in plain memory", id.c_str(), err.c_str());
    } else if (!want_dma && f->dma) {
        f->dma.reset();
    }
    if (!f->dma && f->snap.size() != snap_bytes_) {  // new frame, or the format changed (NV12 <-> RGB) since its last use
        std::vector<uint8_t>().swap(f->snap);
        f->snap.resize(snap_bytes_);
    }
    f->nv12 = frame_nv12_;
    auto pool = pool_;
    return FramePtr(f, [pool](Frame* p) { std::lock_guard<std::mutex> g(pool->mu); pool->free.push_back(p); });
}

size_t Camera::pool_frames() {
    std::lock_guard<std::mutex> g(pool_->mu);
    return pool_->all.size();
}

void Camera::count_run(const std::string& model_id) {
    std::lock_guard<std::mutex> g(runs_mu_);
    ++runs_[model_id];
}

std::map<std::string, uint64_t> Camera::runs() {
    std::lock_guard<std::mutex> g(runs_mu_);
    return runs_;
}

std::pair<size_t, size_t> Camera::job_queues() {
    std::lock_guard<std::mutex> g(mu_);
    return {pending_.size(), inflight_.size()};
}

bool Camera::accept(double t) {
    // ffmpeg already paces frames on the stream clock; this token bucket only caps the sustained arrival rate at fps
    // (burst of 3 allowed, so network/decoder jitter does not drop frames).
    if (dec.fps <= 0) return true;
    tokens_ = last_accept_ > 0 ? std::min(3.0, tokens_ + (t - last_accept_) * dec.fps / 1000.0) : 1.0;
    last_accept_ = t;
    if (tokens_ < 1.0) return false;
    tokens_ -= 1.0;
    return true;
}

void Camera::read_loop(int my_fd) {
    std::vector<uint8_t> scratch;
    for (;;) {
        FramePtr fr = acquire();
        size_t got = 0;
        if (!fr) {  // every frame buffer is in flight: read and drop this frame
            scratch.resize(1 << 16);
            while (got < snap_bytes_) {
                ssize_t r = ::read(my_fd, scratch.data(), std::min(scratch.size(), snap_bytes_ - got));
                if (r <= 0) return;
                got += size_t(r);
            }
            ++decoded;
            ++dropped;
            last_frame = mono_ms();
            got_frame = true;
            continue;
        }
        while (got < snap_bytes_) {
            ssize_t r = ::read(my_fd, fr->px() + got, snap_bytes_ - got);
            if (r <= 0) return;
            got += size_t(r);
        }
        if (!deliver(fr)) return;
    }
}

bool Camera::deliver(const FramePtr& fr) {
    const double t = mono_ms();
    fr->t_mono = t;
    fr->t_epoch = epoch_ms();
    bool take_it;
    {
        std::lock_guard<std::mutex> g(mu_);
        fr->seq = ++seq_;
        latest_ = fr;
        take_it = accept(t);
    }
    ++decoded;
    last_frame = t;
    got_frame = true;
    if (take_it) {
        auto self = weak_from_this().lock();
        if (!self || removed) return false;
        sink_->on_frame(self, fr);
    }
    return true;
}

void Camera::letterbox(Frame& fr, int in_w, int in_h) {
    Frame::Input* in = nullptr;
    for (auto& i : fr.inputs) if (i.w == in_w && i.h == in_h) in = &i;
    if (!in) {
        fr.inputs.push_back({in_w, in_h, std::vector<uint8_t>(size_t(in_w) * in_h * 3, 0)});
        in = &fr.inputs.back();
    }
    const Letterbox lb = make_letterbox(sw, sh, in_w, in_h);
    fr.resize_to_rgb(sw, sh, in->buf.data() + (size_t(lb.py) * in_w + lb.px) * 3, in_w * 3, lb.cw, lb.ch);
}

void Camera::enqueue(const JobPtr& job) {
    std::lock_guard<std::mutex> g(mu_);
    const size_t depth = size_t(std::max(1, o_.queue_depth));
    if (pending_.size() >= depth) {  // NPU is behind: drop the oldest queued frame nobody has started on
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (std::any_of((*it)->taken.begin(), (*it)->taken.end(), [](char c) { return c != 0; })) continue;
            auto f = std::find(inflight_.begin(), inflight_.end(), *it);
            if (f != inflight_.end()) inflight_.erase(f);
            pending_.erase(it);
            ++dropped;
            break;
        }
    }
    pending_.push_back(job);
    inflight_.push_back(job);
}

JobPtr Camera::take(const std::string& model_id) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto it = pending_.begin(); it != pending_.end(); ++it) {
        Job& j = **it;
        for (size_t i = 0; i < j.needs.size(); ++i) {
            if (j.taken[i] || j.needs[i] != model_id) continue;
            j.taken[i] = 1;
            JobPtr r = *it;
            if (std::all_of(j.taken.begin(), j.taken.end(), [](char c) { return c != 0; })) pending_.erase(it);
            return r;
        }
    }
    return nullptr;
}

std::vector<JobPtr> Camera::take_all(const std::string& model_id) {
    std::vector<JobPtr> out;
    for (;;) {
        JobPtr j = take(model_id);
        if (!j) return out;
        out.push_back(std::move(j));
    }
}

std::vector<std::pair<JobPtr, std::string>> Camera::take_stale(double now, double max_age_ms) {
    std::vector<std::pair<JobPtr, std::string>> out;
    std::lock_guard<std::mutex> g(mu_);
    while (!pending_.empty() && now - pending_.front()->fr->t_mono > max_age_ms) {
        JobPtr j = pending_.front();
        pending_.pop_front();
        for (size_t i = 0; i < j->needs.size(); ++i)
            if (!j->taken[i]) { j->taken[i] = 1; out.emplace_back(j, j->needs[i]); }
    }
    return out;
}

std::vector<JobPtr> Camera::complete(Job& j) {
    std::vector<JobPtr> out;
    std::lock_guard<std::mutex> g(mu_);
    j.done = true;
    while (!inflight_.empty() && inflight_.front()->done) {
        out.push_back(std::move(inflight_.front()));
        inflight_.pop_front();
    }
    return out;
}

FramePtr Camera::latest_frame() {
    std::lock_guard<std::mutex> g(mu_);
    return latest_;
}

// ------------------------------------------------------------------ registry
std::vector<std::shared_ptr<Camera>> CameraRegistry::list() {
    std::lock_guard<std::mutex> g(mu_);
    return cams_;
}

std::shared_ptr<Camera> CameraRegistry::get(const std::string& id) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto& c : cams_) if (c->id == id) return c;
    return nullptr;
}

static std::string id_str(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    return "";
}

static std::vector<std::string> list_of(const json& j, const char* key) {
    std::vector<std::string> r;
    auto it = j.find(key);
    if (it != j.end() && it->is_array())
        for (auto& v : *it) { auto s = id_str(v); if (!s.empty()) r.push_back(s); }
    return r;
}

bool CameraRegistry::upsert(const json& j, std::string& err) {
    const std::string id = id_str(j.value("id", json()));
    Camera::Decode d;
    d.url = j.value("url", std::string());
    auto jc = j.find("codec");
    d.codec = (jc != j.end() && jc->is_string()) ? norm_codec(jc->get<std::string>()) : std::string();
    auto num_or_0 = [&](const char* k) {
        auto it = j.find(k);
        return (it != j.end() && it->is_number()) ? std::max(0, it->get<int>()) : 0;
    };
    d.w = num_or_0("width");
    d.h = num_or_0("height");
    if ((d.w > 0) != (d.h > 0)) d.w = d.h = 0;  // half a size is no size
    auto f = j.find("fps");
    d.fps = (f != j.end() && f->is_number()) ? std::max(0.0, f->get<double>()) : 10.0;
    auto sf = j.find("src_fps");
    d.src_fps = (sf != j.end() && sf->is_number()) ? std::clamp(sf->get<double>(), 0.0, 240.0) : 0.0;
    auto sn = j.find("snap");  // [w, h]: decoded-frame bound for this camera
    if (sn != j.end() && sn->is_array() && sn->size() == 2 && (*sn)[0].is_number() && (*sn)[1].is_number()) {
        d.snap_w = std::clamp((*sn)[0].get<int>(), 0, 3840);
        d.snap_h = std::clamp((*sn)[1].get<int>(), 0, 2160);
    }
    if (id.empty() || d.url.empty() || (!d.codec.empty() && d.codec != "h264" && d.codec != "hevc")) {
        err = "bad camera command (need id, url; codec h264|hevc if given)";
        return false;
    }
    auto cfg = std::make_shared<CamConfig>();
    std::set<std::string> seen;
    for (const char* k : {"models", "lowfps_models", "crop_models"})
        for (auto& m : list_of(j, k)) if (seen.insert(m).second) cfg->models.push_back(m);
    auto cl = j.find("classes");
    if (cl != j.end() && cl->is_object())
        for (auto& [k, v] : cl->items())
            if (v.is_array()) {
                auto& dst = cfg->classes[k];
                for (auto& c : v) if (c.is_string()) dst.push_back(c.get<std::string>());
            }
    auto mf = j.find("model_fps");  // {model id: fps}: each detector's own rate on this stream (rate.hpp)
    if (mf != j.end() && mf->is_object())
        for (auto& [k, v] : mf->items())
            if (v.is_number()) cfg->model_fps[k] = std::clamp(v.get<double>(), 0.0, 240.0);
    auto cf = j.find("conf");
    if (cf != j.end() && cf->is_number()) cfg->conf = std::clamp(cf->get<float>(), 0.f, 1.f);
    auto ci = j.find("crop_interval_s");
    if (ci != j.end() && ci->is_number()) cfg->crop_interval_s = std::clamp(ci->get<double>(), 0.0, 3600.0);
    auto pi = j.find("plate_interval_s");
    if (pi != j.end() && pi->is_number()) cfg->plate_interval_s = std::clamp(pi->get<double>(), 0.05, 3600.0);

    std::shared_ptr<Camera> old;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (auto it = cams_.begin(); it != cams_.end(); ++it)
            if ((*it)->id == id) {
                if ((*it)->req == d) { (*it)->set_config(cfg); return true; }
                old = *it;
                cams_.erase(it);
                break;
            }
        auto c = std::make_shared<Camera>(id, d, o_, sink_);
        c->set_config(cfg);
        c->worker = int(std::hash<std::string>{}(id) % size_t(std::max(1, o_.post_threads)));
        c->next_start = mono_ms() + 150.0 * (cams_.size() % 8);  // stagger VPU session creation
        if (old) c->restarts = old->restarts.load();
        cams_.push_back(c);
        ++version_;
        if (c->resolved)
            logf("info", "camera %s %s %dx%d %g fps (cap %g) -> decode %dx%d on %s%s", id.c_str(), c->dec.codec.c_str(),
                 d.w, d.h, d.src_fps, d.fps, c->sw, c->sh, c->software_decode() ? "CPU" : "VPU",
                 old ? " (decode changed, restarting)" : "");
        else
            logf("info", "camera %s fps %g: codec/size not given, probing%s", id.c_str(), d.fps,
                 old ? " (decode changed, restarting)" : "");
    }
    if (old) old->retire();
    return true;
}

void CameraRegistry::remove(const std::string& id) {
    std::shared_ptr<Camera> victim;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (auto it = cams_.begin(); it != cams_.end(); ++it)
            if ((*it)->id == id) { victim = *it; cams_.erase(it); ++version_; break; }
    }
    if (victim) {
        victim->retire();
        emit_camstate(*victim, false);
    }
}

void CameraRegistry::watchdog_tick() {
    const double t = mono_ms();
    for (auto& c : list()) {
        if (c->removed) continue;
        if (!c->resolved) {
            if (c->probe_fail.exchange(0)) {
                logf("warn", "camera %s: %s", c->id.c_str(), c->probe_err.c_str());
                if (c->reported != 0) emit_camstate(*c, false);
                ++c->restarts;
                c->next_start = t + c->backoff_s * 1000;
                c->backoff_s = std::min(o_.max_backoff_s, c->backoff_s * 2);
            } else if (!c->probing && t >= c->next_start) {
                c->start_probe();
            }
            continue;
        }
        if (!c->running) {
            if (t >= c->next_start) c->start();
            continue;
        }
        if (c->got_frame && !c->up) {
            c->up = true;
            c->backoff_s = 1;
            emit_camstate(*c, true);
        }
        const bool stalled = c->got_frame ? (t - c->last_frame > o_.stall_s * 1000)
                                          : (t - c->started_at > o_.startup_grace_s * 1000);
        if (stalled) {
            if (c->reported != 0) emit_camstate(*c, false);  // once per outage (also when it never came up)
            c->up = false;
            c->stop();
            ++c->restarts;
            c->next_start = t + c->backoff_s * 1000;
            c->backoff_s = std::min(o_.max_backoff_s, c->backoff_s * 2);
        }
    }
}

void CameraRegistry::retire_all() {
    for (auto& c : list()) c->retire();
}

void CameraRegistry::clear() {
    std::vector<std::shared_ptr<Camera>> cams;
    {
        std::lock_guard<std::mutex> g(mu_);
        cams.swap(cams_);
        ++version_;
    }
    for (auto& c : cams) c->retire();
}

}  // namespace aibox
