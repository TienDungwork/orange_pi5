// aibox-engine: multi-model perception engine of the ATIN AI Box (Orange Pi 5 / RK3588 build).
//
// Only "sees": decode (ffmpeg + MPP/RGA), model scheduling on the NPU (RKNN), ByteTrack per (camera, class), crop/lowfps
// model hooks, snapshots. No polygons, rules or events (those live in the runner).
// Protocol: JSON Lines on stdin (commands) / stdout (results), see docs/ARCHITECTURE.md §5 and engine/README.md.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdarg>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <malloc.h>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "camera.hpp"
#include "common.hpp"
#include "npu.hpp"
#include "osd.hpp"
#include "scheduler.hpp"
#include "snapshot.hpp"

namespace aibox {

static Options g_options;
const Options& opts() { return g_options; }
std::atomic<bool> g_stop{false};

// ------------------------------------------------------------------ output (stdout is the runner's pipe)
// emit() only queues the line; one writer thread drains the queue into the pipe. A core that stops reading for a
// while (2026-11-24 pi5 bench: single writes blocked up to 9 s) used to block every post worker inside emit(), the
// NPU pipeline stalled and the cameras dropped frames. The queue is bounded: past kOutCap bytes new "boxes" lines
// are dropped (counted, stat out_dropped); every other message is always queued.
static std::mutex g_out_mu;
static std::condition_variable g_out_cv;
static std::deque<std::string> g_out_q;
static size_t g_out_bytes = 0, g_out_peak = 0;
static bool g_out_started = false;
static constexpr size_t kOutCap = size_t(64) << 20;
static std::atomic<uint64_t> g_emit_us{0}, g_emit_max_us{0}, g_out_dropped{0};

static void out_writer() {
    std::string buf;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_out_mu);
            g_out_cv.wait(lk, [] { return !g_out_q.empty(); });
            buf.clear();
            while (!g_out_q.empty() && buf.size() < (size_t(1) << 20)) {  // one write for everything queued (<= 1 MB)
                buf += g_out_q.front();
                g_out_bytes -= g_out_q.front().size();
                g_out_q.pop_front();
            }
            g_out_cv.notify_all();  // emit_flush()
        }
        const auto t1 = std::chrono::steady_clock::now();
        std::fwrite(buf.data(), 1, buf.size(), stdout);
        std::fflush(stdout);
        const uint64_t w = uint64_t(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count());
        g_emit_us += w;
        uint64_t m = g_emit_max_us.load();
        while (w > m && !g_emit_max_us.compare_exchange_weak(m, w)) {}
    }
}

void emit(const json& j) {
    osd_note(j);
    std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
    s.push_back('\n');
    auto t = j.find("t");
    const bool boxes = t != j.end() && t->is_string() && t->get_ref<const std::string&>() == "boxes";
    {
        std::lock_guard<std::mutex> g(g_out_mu);
        if (!g_out_started) {
            g_out_started = true;
            std::thread(out_writer).detach();
        }
        if (boxes && g_out_bytes + s.size() > kOutCap) {
            ++g_out_dropped;
            return;
        }
        g_out_bytes += s.size();
        g_out_peak = std::max(g_out_peak, g_out_bytes);
        g_out_q.push_back(std::move(s));
    }
    g_out_cv.notify_all();
}

// wait (at most timeout_ms) until the writer took everything queued (shutdown)
static void emit_flush(int timeout_ms) {
    std::unique_lock<std::mutex> lk(g_out_mu);
    g_out_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [] { return g_out_q.empty(); });
}

static size_t out_peak_take() {
    std::lock_guard<std::mutex> g(g_out_mu);
    const size_t p = g_out_peak;
    g_out_peak = g_out_bytes;
    return p;
}

void logf(const char* level, const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[aibox-engine] %s: %s\n", level, buf);
    if (std::string(level) != "debug") emit({{"t", "log"}, {"level", level}, {"msg", buf}});
}

// ------------------------------------------------------------------ system metrics
static std::pair<long long, long long> cpu_times() {
    std::ifstream f("/proc/stat");
    std::string cpu;
    long long v, total = 0, idle = 0;
    f >> cpu;
    for (int i = 0; i < 10 && f >> v; ++i) { total += v; if (i == 3 || i == 4) idle += v; }
    return {total, idle};
}
static long mem_available_mb() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    long v;
    while (f >> k >> v >> unit) if (k == "MemAvailable:") return v / 1024;
    return -1;
}

// glibc heap counters (MB) + arena count (malloc_info), for the stat line: anon growth = in use (uord) or free
// but not returned to the kernel (ford) / per-thread arenas
static json heap_stats() {
    json r = json::object();
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
    const struct mallinfo2 mi = mallinfo2();
    const double MB = 1024.0 * 1024.0;
    r["arena_mb"] = r2(double(mi.arena) / MB);      // sbrk + arena heaps (non-mmapped)
    r["mmap_mb"] = r2(double(mi.hblkhd) / MB);      // mmapped chunks
    r["mmap_n"] = mi.hblks;
    r["used_mb"] = r2(double(mi.uordblks) / MB);    // in use (non-mmapped)
    r["free_mb"] = r2(double(mi.fordblks) / MB);    // free in the arenas (fragmentation)
    r["top_mb"] = r2(double(mi.keepcost) / MB);
    char* buf = nullptr;
    size_t len = 0;
    if (FILE* f = open_memstream(&buf, &len)) {
        malloc_info(0, f);
        std::fclose(f);
        int n = 0;
        for (const char* p = buf; p && (p = std::strstr(p, "<heap nr=")); ++p) ++n;
        r["arenas"] = n;
        std::free(buf);
    }
#endif
    return r;
}

static void usage() {
    std::fprintf(stderr,
        "aibox-engine [--snap 1920x1080] [--post-threads 4] [--conf 0.10] [--nms 0.45] [--batch-wait-ms 8] [--batch-wait-max-ms 30] [--npu-threads 9] [--npu-cores 3]\n"
        "  [--smooth-pos-hz 0.5] [--smooth-size-hz 0.1] [--smooth-beta 1] [--queue-depth 2] [--pool-mb 40] [--hold-frames 8] [--min-hits 3]\n"
        "  [--track-high 0.3] [--track-low 0.1] [--track-new 0.5] [--track-match 0.8] [--track-buffer 30]\n"
        "  [--track-merge car,motorbike,bus,truck,bicycle|none] [--track-merge-iou 0.6] [--dump-dets DIR]\n"
        "  [--crop-interval 0.25] [--crop-backoff-max 0.75] [--plate-interval 0.4] [--plate-max-tries 60] [--plate-max-reads 25] [--plate-backoff 2] [--no-plate-jpg] [--plate-min-vehicle-px 48] [--plate-conf 0.25] [--plate-char-conf 0.5] [--plate-kpt-conf 0.3] [--plate-kpt-vis 0.25] [--plate-kpt-roi] [--plate-roi-pad5] [--bike-min-conf 0.8] [--helmet-conf 0.5] [--crop-npu-ctx 3] [--attr-all]\n"
        "  [--vehicle-attr-min-px 96] [--vehicle-attr-min-conf 0.5] [--vehicle-attr-good-px 224] [--vehicle-attr-settle 0.3] [--vehicle-attr-max-wait 1.5] [--vehicle-attr-retry-conf 0.6] [--vehicle-attr-retry-area 1.3] [--vehicle-attr-retry-gap 1]\n"
        "  [--vehicle-attr-max-tries 2] [--vehicle-attr-end 2] [--vehicle-attr-end-min-px 64] [--vehicle-attr-held 64] [--cpu-threads 1] [--cpu-queue 16]\n"
        "  [--crop-batch-wait-ms 30] [--embed-batch-wait-ms 100] [--crop-queue 64] [--crop-npu-share 0.2]\n"
        "  [--crop-min-person-px 48] [--face-conf 0.5] [--face-min-px 20] [--stall 4] [--startup-grace 15] [--stat-interval 10]\n"
        "  [--snap-dir /dev/shm/aibox] [--jpeg-quality 85] [--sw-decode] [--sw-max-fps 15] [--vpu-capture-buffers 12] [--vpu-output-buffers 6] [--no-inproc-decode] [--no-vpu-nv12] [--no-dma-frames] [--no-vpu-direct] [--vpu-dec-prio 1] [--vpu-enc-prio 3]\n"
        "  [--osd-cams 2,5|all] [--osd-url rtsp://127.0.0.1:8554/osd/{cam}] [--osd-kbps 4000] [--osd-fps 15] [--osd-height 540]\n"
        "Commands on stdin (JSON lines): {\"cmd\":\"model\"|\"camera\"|\"del\"|\"snap\"|\"embed\"|\"quit\",...}\n"
        "See engine/README.md.\n");
}

static std::string id_of(const json& j) {
    auto it = j.find("id");
    if (it == j.end()) return "";
    if (it->is_string()) return it->get<std::string>();
    if (it->is_number_integer()) return std::to_string(it->get<long long>());
    return "";
}

}  // namespace aibox

using namespace aibox;

int main(int argc, char** argv) {
    Options& o = g_options;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(); std::exit(1); } return argv[++i]; };
        try {
            if (a == "--snap") std::sscanf(next().c_str(), "%dx%d", &o.snap_w, &o.snap_h);
            else if (a == "--post-threads") o.post_threads = std::max(1, std::stoi(next()));
            else if (a == "--conf") o.det_conf = std::stof(next());
            else if (a == "--nms") o.nms_iou = std::stof(next());
            else if (a == "--batch-wait-ms") o.batch_wait_ms = std::stod(next());
            else if (a == "--batch-wait-max-ms") o.batch_wait_max_ms = std::max(0.0, std::stod(next()));
            else if (a == "--npu-threads") o.npu_threads = std::clamp(std::stoi(next()), 1, kNpuSlots);
            else if (a == "--npu-cores") o.npu_cores = std::clamp(std::stoi(next()), 1, 8);
            else if (a == "--smooth-pos-hz") o.smooth_pos_hz = std::max(0.f, std::stof(next()));
            else if (a == "--smooth-size-hz") o.smooth_size_hz = std::max(0.01f, std::stof(next()));
            else if (a == "--smooth-beta") o.smooth_beta = std::max(0.f, std::stof(next()));
            else if (a == "--dump-dets") o.dump_dets = next();
            else if (a == "--queue-depth") o.queue_depth = std::max(1, std::stoi(next()));
            else if (a == "--pool-mb") o.pool_mb = std::max(0.0, std::stod(next()));
            else if (a == "--hold-frames") o.hold_frames = std::max(0, std::stoi(next()));
            else if (a == "--min-hits") o.min_hits = std::max(1, std::stoi(next()));
            else if (a == "--track-high") o.track.track_high_thresh = std::stof(next());
            else if (a == "--track-low") o.track.track_low_thresh = std::stof(next());
            else if (a == "--track-new") o.track.new_track_thresh = std::stof(next());
            else if (a == "--track-match") o.track.match_thresh = std::stof(next());
            else if (a == "--track-buffer") o.track.track_buffer = std::stoi(next());
            else if (a == "--track-merge") o.track_merge = split_list(next());
            else if (a == "--track-merge-iou") o.track_merge_iou = std::clamp(std::stof(next()), 0.1f, 1.f);
            else if (a == "--crop-interval") o.crop_interval_s = std::max(0.0, std::stod(next()));
            else if (a == "--face-window") o.face_window_s = std::max(0.0, std::stod(next()));
            else if (a == "--crop-inflight") o.crop_inflight = std::clamp(std::stoi(next()), 1, 8);
            else if (a == "--crop-batch-wait-ms") o.crop_batch_wait_ms = std::max(0.0, std::stod(next()));
            else if (a == "--embed-batch-wait-ms") o.embed_batch_wait_ms = std::max(0.0, std::stod(next()));
            else if (a == "--crop-queue") o.crop_queue = std::max(1, std::stoi(next()));
            else if (a == "--crop-npu-share") o.crop_npu_share = std::clamp(std::stod(next()), 0.0, 1.0);
            else if (a == "--crop-min-person-px") o.crop_min_person_px = std::max(0, std::stoi(next()));
            else if (a == "--face-conf") o.face_conf = std::clamp(std::stof(next()), 0.01f, 1.f);
            else if (a == "--face-min-px") o.face_min_px = std::max(0, std::stoi(next()));
            else if (a == "--stall") o.stall_s = std::stod(next());
            else if (a == "--startup-grace") o.startup_grace_s = std::stod(next());
            else if (a == "--stat-interval") o.stat_interval = std::max(0.2, std::stod(next()));
            else if (a == "--snap-dir") o.snap_dir = next();
            else if (a == "--jpeg-quality") o.jpeg_quality = std::clamp(std::stoi(next()), 10, 100);
            else if (a == "--sw-decode") o.sw_decode = true;
            else if (a == "--sw-max-fps") o.sw_max_fps = std::clamp(std::stod(next()), 0.0, 240.0);
            else if (a == "--no-vpu-dsl") o.vpu_dsl = false;
            else if (a == "--no-vpu-nv12") o.vpu_nv12 = false;
            else if (a == "--no-dma-frames") o.dma_frames = false;
            else if (a == "--no-vpu-direct") o.vpu_direct = false;
            else if (a == "--vpu-dec-prio") o.vpu_dec_prio = std::clamp(std::stoi(next()), 0, 3);
            else if (a == "--vpu-enc-prio") o.vpu_enc_prio = std::clamp(std::stoi(next()), 0, 3);
            else if (a == "--no-inproc-decode") o.inproc_decode = false;
            else if (a == "--crop-backoff-max") o.crop_backoff_max_s = std::max(0.0, std::stod(next()));
            else if (a == "--plate-interval") o.plate_interval_s = std::max(0.05, std::stod(next()));
            else if (a == "--plate-max-tries") o.plate_max_tries = std::max(0, std::stoi(next()));
            else if (a == "--plate-max-reads") o.plate_max_reads = std::max(0, std::stoi(next()));
            else if (a == "--plate-backoff") o.plate_backoff_s = std::max(0.0, std::stod(next()));
            else if (a == "--no-plate-jpg") o.plate_jpg = false;
            else if (a == "--plate-min-vehicle-px") o.plate_min_vehicle_px = std::max(8, std::stoi(next()));
            else if (a == "--plate-conf") o.plate_conf = std::stof(next());
            else if (a == "--plate-char-conf") o.plate_char_conf = std::stof(next());
            else if (a == "--plate-kpt-conf") o.plate_kpt_conf = std::stof(next());
            else if (a == "--plate-kpt-vis") o.plate_kpt_vis = std::stof(next());
            else if (a == "--no-plate-kpt-roi") o.plate_kpt_roi = false;
            else if (a == "--plate-kpt-roi") o.plate_kpt_roi = true;
            else if (a == "--plate-roi-pad5") o.plate_roi_aioc = false;
            else if (a == "--bike-min-conf") o.bike_min_conf = std::stof(next());
            else if (a == "--crop-npu-ctx") o.crop_npu_ctx = std::stoi(next());
            else if (a == "--attr-all") o.attr_zone_only = false;
            else if (a == "--helmet-conf") o.helmet_conf = std::stof(next());
            else if (a == "--vehicle-attr-min-px") o.vehicle_attr_min_px = std::max(8, std::stoi(next()));
            else if (a == "--vehicle-attr-min-conf") o.vehicle_attr_min_conf = std::clamp(std::stof(next()), 0.f, 1.f);
            else if (a == "--vehicle-attr-good-px") o.vehicle_attr_good_px = std::max(8, std::stoi(next()));
            else if (a == "--vehicle-attr-settle") o.vehicle_attr_settle_s = std::max(0.0, std::stod(next()));
            else if (a == "--vehicle-attr-max-wait") o.vehicle_attr_max_wait_s = std::max(0.0, std::stod(next()));
            else if (a == "--vehicle-attr-retry-conf") o.vehicle_attr_retry_conf = std::clamp(std::stof(next()), 0.f, 1.f);
            else if (a == "--vehicle-attr-retry-area") o.vehicle_attr_retry_area = std::max(1.f, std::stof(next()));
            else if (a == "--vehicle-attr-retry-gap") o.vehicle_attr_retry_gap_s = std::max(0.0, std::stod(next()));
            else if (a == "--vehicle-attr-max-tries") o.vehicle_attr_max_tries = std::clamp(std::stoi(next()), 1, 8);
            else if (a == "--vehicle-attr-end") o.vehicle_attr_end_s = std::max(0.2, std::stod(next()));
            else if (a == "--vehicle-attr-end-min-px") o.vehicle_attr_end_min_px = std::max(8, std::stoi(next()));
            else if (a == "--vehicle-attr-held") o.vehicle_attr_held = std::max(0, std::stoi(next()));
            else if (a == "--cpu-threads") o.cpu_threads = std::clamp(std::stoi(next()), 1, 8);
            else if (a == "--cpu-queue") o.cpu_queue = std::max(1, std::stoi(next()));
            else if (a == "--vpu-capture-buffers") o.vpu_capture_buffers = std::clamp(std::stoi(next()), 2, 32);
            else if (a == "--osd-cams") o.osd_cams = next();
            else if (a == "--osd-url") o.osd_url = next();
            else if (a == "--osd-kbps") o.osd_kbps = std::max(200, std::stoi(next()));
            else if (a == "--osd-fps") o.osd_fps = std::max(0.0, std::stod(next()));
            else if (a == "--osd-height") o.osd_height = std::max(0, std::stoi(next()));
            else if (a == "--vpu-output-buffers") o.vpu_output_buffers = std::clamp(std::stoi(next()), 2, 32);
            else if (a == "-h" || a == "--help") { usage(); return 0; }
            else { usage(); return 1; }
        } catch (const std::exception&) {
            std::fprintf(stderr, "bad value for %s\n", a.c_str());
            return 1;
        }
    }
    // close(stdin) unblocks the command loop's getline so shutdown is prompt
    std::signal(SIGINT, [](int) { g_stop = true; close(STDIN_FILENO); });
    std::signal(SIGTERM, [](int) { g_stop = true; close(STDIN_FILENO); });
    std::signal(SIGPIPE, SIG_IGN);
    {  // mkdir -p snap_dir
        std::string p;
        for (size_t k = 0; k <= o.snap_dir.size(); ++k)
            if (k == o.snap_dir.size() || o.snap_dir[k] == '/') {
                p = o.snap_dir.substr(0, k);
                if (!p.empty()) mkdir(p.c_str(), 0755);
            }
    }

    ffmpeg_major();  // detect once, before any thread forks decoders
    std::string npu_err;
    if (!npu_init(npu_err)) logf("error", "%s (every model will fail to load)", npu_err.c_str());

    Scheduler sched(o);
    CameraRegistry reg(o, &sched);
    sched.set_cameras(&reg);
    sched.start();
    Snapshotter snaps(o);

    // -------- supervision: start/restart decoders with backoff, report state
    std::thread watchdog([&] {
        while (!g_stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            reg.watchdog_tick();
            sched.sweep();
        }
    });

    // -------- periodic stats
    std::thread stat_thread([&] {
        auto c0 = cpu_times();
        double t0 = mono_ms();
        Scheduler::NpuStats n0;
        double crop_q0 = 0, crop_busy0 = 0;
        std::map<std::string, std::pair<uint64_t, uint64_t>> last;  // id -> decoded, processed
        std::map<std::string, std::map<std::string, uint64_t>> last_runs;  // id -> model -> frames scheduled
        while (!g_stop) {
            for (double s = 0; s < o.stat_interval && !g_stop; s += 0.1) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (g_stop) break;
            const double t1 = mono_ms(), dt = (t1 - t0) / 1000.0;
            const auto c1 = cpu_times();
            const auto n1 = sched.npu_stats();
            // NPU ms/s per camera: run time shares scaled to the busy time (overlapping NPU threads counted once),
            // so the cameras add up to npu_busy (aibox-core keeps a 24 h history of them for the NPU budget)
            std::map<std::string, double> cam_npu;
            {
                double raw = 0;
                for (auto& [id, v] : n1.cam_ms) {
                    auto it = n0.cam_ms.find(id);
                    const double d = v - (it == n0.cam_ms.end() ? 0.0 : it->second);
                    if (d > 0) { cam_npu[id] = d; raw += d; }
                }
                // busy_ms = busy core-time / npu_cores; per-camera NPU ms go out in core-ms (the budget's unit,
                // NPU_CAPACITY_MS_PER_S = cores x 900)
                const double k = raw > 0 ? (n1.busy_ms - n0.busy_ms) / raw * std::max(1, o.npu_cores) : 0.0;
                for (auto& [id, d] : cam_npu) d = d * k / dt;
            }
            std::vector<double> lat = sched.take_latencies();
            std::sort(lat.begin(), lat.end());
            auto q = [&](double p) { return lat.empty() ? 0.0 : lat[std::min(lat.size() - 1, size_t(lat.size() * p))]; };
            double dec = 0, proc = 0;
            int up = 0, n = 0;
            uint64_t dropped = 0;
            json per_cam = json::object();
            std::map<std::string, std::pair<uint64_t, uint64_t>> now_last;
            std::map<std::string, std::map<std::string, uint64_t>> now_runs;
            for (auto& c : reg.list()) {
                auto it = last.find(c->id);
                const auto l = it == last.end() ? std::make_pair(uint64_t(0), uint64_t(0)) : it->second;
                const uint64_t d = c->decoded, p = c->processed;
                const double df = (d >= l.first ? d - l.first : d) / dt, pf = (p >= l.second ? p - l.second : p) / dt;
                now_last[c->id] = {d, p};
                dec += df; proc += pf; ++n; up += c->up ? 1 : 0;
                dropped += c->dropped;
                per_cam[c->id] = {{"proc", r2(pf)}, {"dec", r2(df)}, {"decode", c->decode_mode()}};
                {
                    auto ci = cam_npu.find(c->id);
                    per_cam[c->id]["npu_ms"] = r2(ci == cam_npu.end() ? 0.0 : ci->second);
                }
                // frames per second each detector ran on (model_fps at work: face 20 + person 15 on one stream)
                json mr = json::object();
                auto& lr = last_runs[c->id];
                for (auto& [mid, cnt] : c->runs()) {
                    auto li = lr.find(mid);
                    const uint64_t l0 = li == lr.end() ? 0 : li->second;
                    mr[mid] = r2((cnt >= l0 ? cnt - l0 : cnt) / dt);
                    now_runs[c->id][mid] = cnt;
                }
                if (!mr.empty()) per_cam[c->id]["models"] = std::move(mr);
            }
            last.swap(now_last);
            last_runs.swap(now_runs);
            json mem = heap_stats();
            {
                uint64_t trk = 0, tracks = 0, ema = 0, fb = 0, cl = 0, frames = 0, pend = 0, infl = 0;
                for (auto& c : reg.list()) {
                    trk += c->n_trackers; tracks += c->n_tracks; ema += c->n_ema; fb += c->n_face_best;
                    cl += c->n_crop_last; frames += c->pool_frames();
                    auto [p, i] = c->job_queues();
                    pend += p; infl += i;
                }
                mem["trackers"] = trk; mem["tracks"] = tracks; mem["ema"] = ema; mem["face_best"] = fb;
                mem["crop_last"] = cl; mem["frames"] = frames; mem["pending"] = pend; mem["inflight"] = infl;
                mem["snap_q"] = snaps.queued();
                mem.update(sched.mem_stats());
            }
            const uint64_t calls = n1.calls - n0.calls, frames = n1.frames - n0.frames;
            json crop = sched.crop_stats();
            const double crop_q1 = crop["queued"].get<double>(), crop_busy1 = crop["busy_ms"].get<double>();
            emit({{"t", "stat"},
                  {"decoded_fps", r2(dec)},
                  {"processed_fps", r2(proc)},
                  {"npu_busy", r4((n1.busy_ms - n0.busy_ms) / 1000.0 / dt)},
                  {"frames_per_call", r2(calls ? double(frames) / calls : 0.0)},
                  {"e2e_p50_ms", r2(q(.5))},
                  {"e2e_p95_ms", r2(q(.95))},
                  {"cpu", r4(1.0 - double(c1.second - c0.second) / double(std::max(1LL, c1.first - c0.first)))},
                  {"mem_avail_mb", mem_available_mb()},
                  {"cams", n},
                  {"up", up},
                  {"queue_dropped", (unsigned long long)dropped},
                  // stdout writer since the last stat: write time total / longest write (ms), queue peak (KB),
                  // boxes lines dropped because the core did not read (cumulative)
                  {"emit_ms", r2(double(g_emit_us.exchange(0)) / 1000.0)},
                  {"emit_max_ms", r2(double(g_emit_max_us.exchange(0)) / 1000.0)},
                  {"out_peak_kb", (unsigned long long)(out_peak_take() / 1024)},
                  {"out_dropped", (unsigned long long)g_out_dropped.load()},
                  {"hook_runs", sched.hook_runs()},
                  {"crop_runs_s", r2((crop_q1 - crop_q0) / dt)},
                  {"crop_dropped", crop["dropped"]},
                  {"crop_npu_busy", r4((crop_busy1 - crop_busy0) / 1000.0 / dt)},
                  {"crop", crop["models"]},
                  {"mem", mem},
                  {"per_cam", per_cam}});
            c0 = c1; t0 = t1; n0 = n1; crop_q0 = crop_q1; crop_busy0 = crop_busy1;
        }
    });

    // -------- commands from the runner
    emit(sched.models_msg());
    logf("info", "ready (%s NPU%s)",
#ifdef AIBOX_FAKE_NPU
         "fake",
#else
         "RKNN",
#endif
         o.sw_decode ? ", software decode" : "");
    std::string line;
    while (!g_stop && std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        json j;
        try {
            j = json::parse(line);
        } catch (const std::exception& e) {
            logf("warn", "bad json on stdin: %s", e.what());
            continue;
        }
        if (!j.is_object()) { logf("warn", "command must be a JSON object"); continue; }
        const std::string cmd = j.value("cmd", std::string());
        try {
            if (cmd == "model") {
                sched.upsert_model(j);
            } else if (cmd == "unload") {  // {"cmd":"unload","id":model}
                sched.unload_model(id_of(j));
            } else if (cmd == "camera") {
                std::string err;
                if (!reg.upsert(j, err)) logf("warn", "%s: %s", err.c_str(), line.c_str());
            } else if (cmd == "del") {
                reg.remove(id_of(j));
            } else if (cmd == "snap") {
                const std::string id = id_of(j);
                std::string req = j.value("req", std::string());
                if (req.empty()) req = id + "-" + std::to_string(epoch_ms());
                snaps.request(reg.get(id), id, req);
            } else if (cmd == "embed") {
                json r = sched.embed(j);  // null: answered later by the crop thread
                if (!r.is_null()) emit(r);
            } else if (cmd == "skip_crop") {  // {"cmd":"skip_crop","id":cam,"cls":"person","tracks":[ids]}
                auto c = reg.get(id_of(j));
                std::vector<int> tracks;
                auto t = j.find("tracks");
                if (t != j.end() && t->is_array())
                    for (auto& v : *t) if (v.is_number_integer()) tracks.push_back(v.get<int>());
                if (c) c->set_skip_tracks(j.value("cls", std::string("person")), std::move(tracks));
            } else if (cmd == "crop_only") {  // {"cmd":"crop_only","id":cam,"cls":"car","tracks":[ids] | null (= all)}
                auto c = reg.get(id_of(j));
                std::vector<int> tracks;
                auto t = j.find("tracks");
                const bool all = t == j.end() || !t->is_array();
                if (!all)
                    for (auto& v : *t) if (v.is_number_integer()) tracks.push_back(v.get<int>());
                if (c) c->set_only_tracks(j.value("cls", std::string()), all, std::move(tracks));
            } else if (cmd == "quit") {
                break;
            } else {
                logf("warn", "unknown command: %s", cmd.c_str());
            }
        } catch (const std::exception& e) {
            logf("warn", "command %s failed: %s", cmd.c_str(), e.what());
        }
    }
    // stdin closed (runner gone) or quit: shut down cleanly so no ffmpeg is left behind
    g_stop = true;
    watchdog.join();
    stat_thread.join();
    sched.stop();
    osd_stop();
    reg.retire_all();
    reg.clear();             // drops queued jobs (they hold model references)
    sched.release_models();  // unload graphs before the NPU runtime goes away
    npu_deinit();
    emit_flush(2000);
    return 0;
}
