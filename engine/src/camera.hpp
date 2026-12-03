// Camera: RTSP copy (ffmpeg) -> MPP decode + RGA to RGB at the snapshot size (in process, src/vdec.cpp; fallback: a 2nd
// ffmpeg process converting on the CPU), frame pool, per-camera job FIFO, restart/watchdog. Knows nothing about models: every decoded frame is handed to a FrameSink (the scheduler),
// which letterboxes it for the models the camera uses and enqueues a Job.
#pragma once

#include <atomic>
#include <deque>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <thread>
#include <vector>

#include "common.hpp"
#include "dmabuf.hpp"
#include "rate.hpp"

namespace aibox {

// Processing config of a camera (changes without restarting the decoder).
struct CamConfig {
    std::vector<std::string> models;                          // union of models / crop_models / lowfps_models
    std::map<std::string, std::vector<std::string>> classes;  // model id -> class filter (missing = all classes)
    // detector id -> frames per second it runs on this camera ("model_fps"; missing / 0 = every frame, lowfps: its
    // manifest fps). The camera "fps" (decode cap) is the fastest of them; see rate.hpp.
    std::map<std::string, double> model_fps;
    float conf = 0.25f;                                       // lowest confidence any rule of this camera needs
    double crop_interval_s = -1;                              // crop models per track at most every S s (-1 = --crop-interval)
    double plate_interval_s = -1;                             // plate reads per track at most every S s (-1 = --plate-interval)
};

struct Frame {
    // decoded frame sw x sh: packed RGB, or NV12 (nv12: in-process VPU decode, half the bytes; image.hpp). Readers go
    // through region_rgb / rgb so they never care which.
    std::vector<uint8_t> snap;
    // RK3588 NV12 frames: the pixels live in a CPU-cached dma-buf instead of snap (RGA writes it, the MPP JPEG
    // encoder reads it by fd, no copies; dmabuf.hpp). px() = wherever the pixels are.
    std::unique_ptr<DmaBuf> dma;
    bool nv12 = false;
    const uint8_t* px() const { return dma ? dma->p : snap.data(); }
    uint8_t* px() { return dma ? dma->p : snap.data(); }
    // packed RGB of the region [x0, x0+w) x [y0, y0+h) (clamped by the caller) of this sw x sh frame
    void region_rgb(int sw, int sh, int x0, int y0, int w, int h, std::vector<uint8_t>& out) const;
    // the whole frame as packed RGB: snap itself, or converted into tmp
    const uint8_t* rgb(int sw, int sh, std::vector<uint8_t>& tmp) const;
    // letterbox-style resize of the whole frame into an RGB destination (resize_rgb sampling)
    void resize_to_rgb(int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh) const;
    struct Input {
        int w = 0, h = 0;
        std::vector<uint8_t> buf;  // letterboxed NHWC RGB w x h (padding stays 0)
    };
    std::vector<Input> inputs;
    double t_mono = 0;
    long long t_epoch = 0;
    uint64_t seq = 0;
    const uint8_t* input(int w, int h) const {
        for (auto& i : inputs) if (i.w == w && i.h == h) return i.buf.data();
        return nullptr;
    }
};
using FramePtr = std::shared_ptr<Frame>;

struct ModelRt;

// One decoded frame that some detector models must process; joined before tracking/output.
struct Job {
    FramePtr fr;
    std::shared_ptr<const CamConfig> cfg;
    std::vector<std::string> needs;  // detector model ids (frame stage + due lowfps)
    std::vector<char> taken;         // per need: picked by that model's gather thread (camera mutex)
    struct Res {
        std::shared_ptr<ModelRt> m;  // null if skipped (model gone/failed)
        std::vector<Det> dets;
    };
    std::map<std::string, Res> res;  // post worker only
    int remaining = 0;               // post worker only
    bool done = false;               // camera mutex
};
using JobPtr = std::shared_ptr<Job>;

class Camera;
class FrameSink {
public:
    virtual ~FrameSink() = default;
    virtual void on_frame(const std::shared_ptr<Camera>& cam, const FramePtr& fr) = 0;
};

class Camera : public std::enable_shared_from_this<Camera> {
public:
    struct Decode {
        std::string url, codec;  // codec: h264 | hevc ("" = unknown: probed, default h264)
        int w = 0, h = 0;        // source size (0 = unknown: probed with ffprobe before the first start)
        double fps = 0;          // processing cap, 0 = every decoded frame
        double src_fps = 0;      // source frame rate (0 = unknown) -> decoder choice (Options::sw_max_fps)
        int snap_w = 0, snap_h = 0;  // decoded-frame bound for this camera ("snap": [w, h]; 0 = --snap): plates need more pixels
        bool operator==(const Decode& o) const {
            return url == o.url && codec == o.codec && w == o.w && h == o.h && fps == o.fps && src_fps == o.src_fps &&
                   snap_w == o.snap_w && snap_h == o.snap_h;
        }
    };

    Camera(std::string id, Decode d, const Options& o, FrameSink* sink);
    ~Camera();

    const std::string id;
    const Decode req;    // as requested by the camera command (compared on update)
    Decode dec;          // resolved (codec/size filled by the probe); fixed once `resolved` is set
    int sw = 0, sh = 0;  // decoded (snapshot) size
    int worker = 0;      // post worker index

    std::shared_ptr<const CamConfig> config() const;
    void set_config(std::shared_ptr<const CamConfig> c);

    // Tracks the runner already identified ({"cmd":"skip_crop"}): no crop-stage models (face det/embedding) run on
    // them until the track ends. Replaced as a whole per detector class.
    void set_skip_tracks(const std::string& cls, std::vector<int> tracks);
    bool skip_track(const std::string& cls, int track) const;
    // Allow-list per detector class ({"cmd":"crop_only"}): while set, crop-stage models (plate det/read, vehicle
    // attributes) run only on these tracks, e.g. plates read only for vehicles inside the function's zone. Detection
    // and tracking stay whole-frame. `all` = no list for that class (every track, the default).
    void set_only_tracks(const std::string& cls, bool all, std::vector<int> tracks);
    bool crop_allowed(const std::string& cls, int track) const;

    void start();
    void stop();
    // codec/size unknown: run ffprobe on a background thread (watchdog); sets resolved or probe_fail
    void start_probe();
    std::atomic<bool> resolved{false}, probing{false};
    std::atomic<int> probe_fail{0};
    std::string probe_err;  // written by the probe thread before probe_fail
    void retire();  // permanently stop (removed or replaced); the watchdog never restarts it

    // ---- frame flow
    void letterbox(Frame& fr, int in_w, int in_h);  // reader thread
    void enqueue(const JobPtr& job);                // reader thread: FIFO, drops the oldest untaken job when full
    JobPtr take(const std::string& model_id);       // gather threads: oldest job needing model_id
    std::vector<JobPtr> take_all(const std::string& model_id);  // cancel a model's pending needs
    // Safety net: jobs pending longer than max_age_ms (a needed model vanished between planning and enqueue) are
    // taken for every remaining need; the caller completes them without those models.
    std::vector<std::pair<JobPtr, std::string>> take_stale(double now, double max_age_ms);
    std::vector<JobPtr> complete(Job& j);           // post worker: mark done, pop finished jobs in frame order
    FramePtr latest_frame();

    // ---- stats / state
    std::atomic<uint64_t> decoded{0}, processed{0}, dropped{0}, restarts{0};
    std::atomic<double> last_frame{0}, started_at{0};
    std::atomic<bool> got_frame{false}, up{false}, running{false}, removed{false};
    int reported = -1;  // last camstate sent: -1 none, 0 down, 1 up (watchdog / registry)
    double backoff_s = 1, next_start = 0;

    std::shared_ptr<void> post_state;           // tracker state, only touched by this camera's post worker
    // memory counters for the stat line: per-track state sizes, published by the post worker after each frame
    std::atomic<uint32_t> n_trackers{0}, n_tracks{0}, n_ema{0}, n_face_best{0}, n_crop_last{0};
    size_t pool_frames();                        // frame buffers allocated (in flight + free)
    std::pair<size_t, size_t> job_queues();      // pending, inflight
    std::map<std::string, RateGate> gates;  // detector id -> its frame gate (model_fps), reader thread only
    void count_run(const std::string& model_id);  // reader thread: the model was scheduled on a frame
    std::map<std::string, uint64_t> runs();       // stat thread: frames scheduled per model since start

public:
    bool software_decode() const;  // decoder for the resolved stream (see Options::sw_max_fps)
    // "mpp" (in-process MPP decode + RGA to RGB) | "mpp+ffmpeg" (MPP NV12, CPU RGB in a 2nd ffmpeg) | "cpu"
    const char* decode_mode() const;

private:
    FramePtr acquire();
    void read_loop(int fd);
    // in-process VPU decode (vdec.cpp): 1 = cannot decode here -> ffmpeg pipeline, 2 = no NV12 here -> retry RGB,
    // 3 = the direct V4L2 decoder failed -> restart with libavcodec
    int vdec_loop(int fd);
    bool deliver(const FramePtr& fr);  // a filled frame -> stats, latest, fps cap, sink; false = camera removed
    bool inproc_now() const;
    bool nv12_now() const;  // the in-process decoder would write NV12 frames
    void probe_loop();
    bool resolve(const std::string& codec, int w, int h);
    bool accept(double t);

    const Options& o_;
    FrameSink* sink_;
    size_t snap_bytes_ = 0;   // bytes of one decoded frame of the running decoder (RGB or NV12); set by start()
    bool frame_nv12_ = false;  // the running decoder writes NV12 frames (set by start(), read by its reader thread)

    struct Pool {
        std::mutex mu;
        std::vector<std::unique_ptr<Frame>> all;
        std::vector<Frame*> free;
        size_t max = 0;
        // trim: most frames in use in the current / previous window (acquire); idle frames above that are released
        size_t peak = 0, peak_prev = 0;
        double window_t = 0;
    };
    std::shared_ptr<Pool> pool_;

    mutable std::mutex mu_;  // frames, jobs, config
    mutable std::mutex skip_mu_;
    std::map<std::string, std::set<int>> skip_;  // class -> track ids (skip_crop)
    std::map<std::string, std::set<int>> only_;  // class -> the only track ids cropped (crop_only); absent = all
    std::mutex runs_mu_;
    std::map<std::string, uint64_t> runs_;
    std::shared_ptr<const CamConfig> cfg_;
    FramePtr latest_;
    std::deque<JobPtr> pending_;   // not yet taken by every needed model, oldest first
    std::deque<JobPtr> inflight_;  // all live jobs in frame order (output order)
    uint64_t seq_ = 0;
    double last_accept_ = 0, tokens_ = 0;

    std::mutex ctl_mu_;  // serializes start/stop between the watchdog and the command thread
    std::atomic<bool> inproc_ok_{true};  // cleared when the in-process decoder could not deliver RGB (sticky)
    std::atomic<bool> dma_warned_{false};  // dma-buf frame allocation failed once (logged once)
    std::atomic<bool> nv12_ok_{true};    // cleared when the VPU gave no NV12 at sw x sh (sticky: RGB from then on)
    std::atomic<bool> direct_ok_{true};  // cleared when the direct V4L2 decoder failed here (sticky: libavcodec)
    std::atomic<bool> inproc_on_{false};  // the running decoder is the in-process one
    pid_t pid_ = -1;
    int fd_ = -1;
    std::thread reader_;
    pid_t probe_pid_ = -1;
    std::thread prober_;
};

class CameraRegistry {
public:
    CameraRegistry(const Options& o, FrameSink* sink) : o_(o), sink_(sink) {}
    std::vector<std::shared_ptr<Camera>> list();
    std::shared_ptr<Camera> get(const std::string& id);
    uint64_t version() const { return version_.load(); }
    // {"cmd":"camera",...}: add, update config in place, or restart decode if url/codec/size/fps changed.
    bool upsert(const json& cmd, std::string& err);
    void remove(const std::string& id);
    void watchdog_tick();
    void retire_all();
    void clear();

private:
    const Options& o_;
    FrameSink* sink_;
    std::mutex mu_;
    std::vector<std::shared_ptr<Camera>> cams_;
    std::atomic<uint64_t> version_{0};
};

void emit_camstate(Camera& c, bool up);
bool inproc_decode_built();  // engine built with the libav headers (CMake AIBOX_LIBAV)
int ffmpeg_major();  // detected once (main calls it at startup)

}  // namespace aibox
