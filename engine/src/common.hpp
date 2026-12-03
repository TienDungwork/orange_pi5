// Shared helpers of aibox-engine: clocks, options, the stdout JSON-lines writer and logging.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "bytetrack.hpp"
#include "json.hpp"

namespace aibox {

using Clock = std::chrono::steady_clock;
inline double mono_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
inline long long epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
// Round for JSON output (nlohmann prints the shortest round-trip form, so 0.1234 stays short).
inline double r4(double v) { return std::round(v * 1e4) / 1e4; }
inline double r2(double v) { return std::round(v * 1e2) / 1e2; }

// "a,b,c" -> {a, b, c} (empty items skipped); "none" -> {}
inline std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    if (s == "none") return out;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t e = std::min(s.find(',', p), s.size());
        if (e > p) out.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return out;
}

// Letterbox geometry from a decoded frame (sw x sh) into an NPU input (in_w x in_h).
struct Letterbox {
    int cw = 0, ch = 0, px = 0, py = 0;
    float s = 1;
};
inline Letterbox make_letterbox(int sw, int sh, int in_w, int in_h) {
    Letterbox lb;
    lb.s = std::min(float(in_w) / sw, float(in_h) / sh);
    lb.cw = std::min(in_w, int(std::lround(sw * lb.s)));
    lb.ch = std::min(in_h, int(std::lround(sh * lb.s)));
    lb.px = (in_w - lb.cw) / 2;
    lb.py = (in_h - lb.ch) / 2;
    return lb;
}

// Detection in decoded-frame pixels.
struct Det {
    float x1, y1, x2, y2, score;
    int cls;  // index into the model's classes
};

struct Options {
    // decoded frame bound (= snapshot size for 16:9 sources); v0.7.3: was 720p. RK3588 (2026-11-24): 2688x1520, the
    // 2K cameras' own size, kept as NV12 (6.1 MB, as much as RGB at 1904x1076): plates / OCR are cut from it at full
    // resolution; a camera's "snap" request (core: HD for plate / face rules) can only raise this bound
    int snap_w = 2688, snap_h = 1520;
    int post_threads = 4;
    float det_conf = 0.10f;           // detector threshold fed to the tracker (ByteTrack uses low-score dets)
    float nms_iou = 0.45f;
    double batch_wait_ms = 8;         // wait to fill the largest batch
    // NPU threads (1..4): thread k runs its batches on RKNN context slot k = NPU core k % 3 of the RK3588, so 3
    // keeps all cores busy. Every graph gets one context per thread (weights shared).
    int npu_threads = 9;              // RK3588: 3 RKNN contexts per core (slot k -> core k % npu_cores); 2026-11-24 load test: 9 > 6
    int npu_cores = 3;                // npu_busy = busy core-time / (cores * wall time)
    double batch_wait_max_ms = 30;    // ... and while the NPU is busy anyway, keep filling up to this long
    double stat_interval = 10;
    double stall_s = 4, startup_grace_s = 15, max_backoff_s = 30;
    // Output box smoothing: One-Euro filter per track on centre and size (scale-invariant: speed in box heights/s).
    // Cutoff = min cutoff + beta * speed: strong smoothing for a standing person, little lag when moving. Measured on
    // 16 live cameras (tools/bbox_jitter.py): frame-to-frame jitter of still people 2.7 -> 1.2 % (centre) and
    // 4.8 -> 1.5 % (size) of the box height vs the old EMA 0.85; visible jumps (> 3 %) 52 -> 5 % of frames.
    float smooth_pos_hz = 0.5f;       // min cutoff for the centre (0 = smoothing off: raw detector boxes)
    float smooth_size_hz = 0.1f;      // min cutoff for width/height (sizes are the noisiest part)
    float smooth_beta = 1.0f;         // cutoff increase per box-height/s of speed
    float smooth_dcut_hz = 1.0f;      // cutoff of the speed estimate
    std::string dump_dets;            // dir: append raw detections per camera (<dir>/<cam>.jsonl) for tracker replay
    int queue_depth = 2;              // frames buffered per camera before the oldest is dropped
    // frame pool per camera: queue_depth + 6 frames, at most this many MB of decoded snapshots (never below
    // queue_depth + 3 frames; 0 = no byte bound). lazybuf.hpp pool_max_frames.
    double pool_mb = 40;
    int hold_frames = 8;              // keep a missed track's predicted box this many frames (0 = off)
    int min_hits = 3;                 // output a track only after it has existed this many frames
    // Classes of one detector tracked by one tracker (track_stage.hpp): a vehicle the detector calls car on one
    // frame and motorbike on the next keeps one track (and one reported class). Empty = one tracker per class.
    std::vector<std::string> track_merge{"car", "motorbike", "bus", "truck", "bicycle"};
    float track_merge_iou = 0.6f;     // merged classes: detections overlapping this much are one object
    double crop_interval_s = 0.25;    // crop-stage models run at most once per track per this interval
    // a track whose face crops keep showing no face is re-checked less often, at most every this many seconds (a
    // face resets it). Not longer: on a ceiling camera a face is often visible for only ~1 s.
    double crop_backoff_max_s = 0.75;
    // head boxes (head detector, not person boxes): the best "good" head crop of a track within this window goes to
    // the face detector + embedding, one per window (the pi5 face pipeline's gather: best of 1 s per person)
    double face_window_s = 1.0;
    // Crop-stage NPU models (face_det -> embedding): per-model queues fed by every camera, batched on the NPU thread
    // only when no detector batch is waiting (frame inference keeps priority).
    int crop_inflight = 3;            // crop batches in flight per crop model (RK3588 b1 graphs; pi6: 1)
    // RKNN contexts of a crop-stage model (detectors: npu_threads). A crop model never has more than crop_inflight
    // batches running, so more contexts only hold memory: attr_b0 FP16 has a 30 MB internal buffer per context
    // (9 contexts 300 MB, 3: 118 MB). 0 = npu_threads.
    int crop_npu_ctx = 3;
    int crop_ctx() const { return crop_npu_ctx > 0 ? std::min(crop_npu_ctx, npu_threads) : npu_threads; }
    double crop_batch_wait_ms = 30;   // run a partial batch once its oldest crop waited this long
    double embed_batch_wait_ms = 100; // same for embedding models (face recognition is not latency-critical)
    int crop_queue = 64;              // queued crops per model; beyond, the oldest is dropped (stat crop_dropped)
    // crop batches may always use this NPU share (more while detectors leave it idle). pi5 vehicle parity (8 x 2K @20,
    // no dropped frames): 0.3 let plate / helmet bursts take the NPU from the detectors; at 0.2 crops wait instead
    double crop_npu_share = 0.2;
    int crop_min_person_px = 48;      // person box height (decoded-frame pixels) below which no face crop is made
    // license plates (plate.hpp): a vehicle crop (+5 % each side) per track at most every plate_interval_s (the pi5
    // ALPR took 5 shots in 2 s), none for vehicles smaller than plate_min_vehicle_px on either side
    double plate_interval_s = 0.4;
    // safety net per track (plate_gate.hpp): after this many crops / plate texts, one crop every plate_backoff_s
    int plate_max_tries = 60, plate_max_reads = 25;  // reads: server_aioc max_recognize_times 25 (core stops earlier)
    double plate_backoff_s = 2.0;
    bool plate_jpg = true;            // plate attrs carry "jpg": the plate as read, with a margin
    int plate_min_vehicle_px = 48;
    float plate_conf = 0.25f, plate_char_conf = 0.50f, plate_nms = 0.50f;  // digits: server_aioc 0.5 / 0.5
    // plate_kpt (the pi5 ALPR's plate_kpt_i8f16.yaml): plate conf; warp only when all 4 corners have visibility >=
    // plate_kpt_vis (else the corners' bounding box is cut); the plate centre must lie in x 0.15-0.85, y 0.35-1.0 of
    // the vehicle crop (>= 2 % off its border) and the plate must not touch the crop border (plate_kpt_roi)
    // pi5 vehicle parity (2026-11-24): server_aioc's values - plate conf 0.3, corners >= 0.25 (3 suffice)
    float plate_kpt_conf = 0.3f, plate_kpt_vis = 0.25f;
    bool plate_kpt_roi = false;  // pi6's plate_det has no ROI; the ALPR's ROI lost 7-14 % good reads (--plate-kpt-roi)
    // plate locator input = server_aioc's ROI: the vehicle box with y2 + 10 px (1080-line frame), expanded 30 %
    // (15 % a side); false (--plate-roi-pad5): the box + 5 % a side (the pi5 ALPR)
    bool plate_roi_aioc = true;
    // vehicle_attr only on tracks the core listed for plate reads (server_aioc: attributes of plate-read vehicles in
    // the PLATE zone); false (--attr-all): every car / bus / truck track of the camera
    bool attr_zone_only = true;
    // helmet samples (helmet_gate.hpp, crop.cpp): the bike filter passes "good" with conf >= bike_min_conf; heads with
    // conf >= helmet_conf after NMS helmet_nms (server_aioc: classifier-threshold 0.8, helmet 0.5 / 0.7)
    float bike_min_conf = 0.8f, helmet_conf = 0.5f, helmet_nms = 0.7f;
    // vehicle attributes (attr_gate.hpp): brand / color / seat once per car track, on its closest view: the best
    // qualifying box (short side >= min_px, conf >= min_conf, off the border, aspect <= 2.5), sent once it is
    // >= good_px, or the car got no closer for settle_s, at the latest max_wait_s after the first qualifying box;
    // one retry when the result's conf < retry_conf on a box >= retry_area x larger, >= retry_gap_s later; a track
    // ending (no detection for end_s) without a qualifying box sends its best box >= end_min_px. Crops held by all
    // cameras: at most vehicle_attr_held (240x240 RGB, 173 KB each).
    int vehicle_attr_min_px = 96;
    float vehicle_attr_min_conf = 0.5f;
    int vehicle_attr_good_px = 224;
    double vehicle_attr_settle_s = 0.3, vehicle_attr_max_wait_s = 1.5;
    float vehicle_attr_retry_conf = 0.6f, vehicle_attr_retry_area = 1.3f;
    double vehicle_attr_retry_gap_s = 1.0;
    int vehicle_attr_max_tries = 2;
    double vehicle_attr_end_s = 2.0;
    int vehicle_attr_end_min_px = 64;
    int vehicle_attr_held = 64;
    // runtime cpu models (cpu_model.hpp): ONNX Runtime intra-op threads per model (manifest `threads` overrides; pi6
    // car_attr_240: 86 ms per crop with 1, 59 ms with 2) and the bounded job queue of each model's worker
    int cpu_threads = 1;
    int cpu_queue = 16;
    float face_conf = 0.5f;           // face detector score threshold
    int face_min_px = 20;             // faces narrower than this (decoded-frame pixels) are ignored
    int jpeg_quality = 85;
    // mvx decoder buffer counts. Each capture buffer is one decoded frame (dma-heap "system", not CMA): 1080p RGB24
    // 6.2 MB, NV12 3.1 MB. The CIX libavcodec refuses fewer than 12 / 6.
    int vpu_capture_buffers = 12;
    int vpu_output_buffers = 6;
    bt::Config track;
    std::string snap_dir = "/dev/shm/aibox";
    bool sw_decode = false;           // software decoders (-c:v h264/hevc) instead of *_v4l2m2m (x86 tests)
    // Only with the 2-stage ffmpeg pipeline (no in-process decode): low-fps H.264 sources (<= sw_max_fps,
    // <= sw_max_pixels) use the software decoder, because that pipeline's VPU stage holds about one extra frame
    // (100 ms at 10 fps). The in-process VPU decoder does not, so it is used for every stream. 0 = always VPU.
    double sw_max_fps = 15;
    bool vpu_dsl = false;             // VPU decodes straight to the snapshot size (no CPU scaling)
    bool inproc_decode = true;        // VPU decode in this process, RGB from the VPU (vdec.cpp); off = 2nd ffmpeg
    // in-process decode to NV12 instead of RGB24 (vdec.cpp): half the bytes in VPU capture buffers and in the frame
    // pool (pi6 1080p H.264: 129 -> 88 MB per camera in the decoder alone, same 915 fps VPU throughput), any width
    // (RGB needs a multiple of 64); RGB is made on the CPU only where needed (letterbox, crops, snapshots)
    bool vpu_nv12 = true;             // RK3588: RGA copies MPP's NV12 into the frame pool (vdec.cpp); off = RGB24
    bool dma_frames = true;           // RK3588: NV12 frames in dma-bufs (RGA writes, MPP JPEG reads by fd; dmabuf.hpp)
    // the VPU driven directly over V4L2 (mvx.hpp) instead of through the CIX libavcodec, for NV12 decode at the
    // stream's size and for the OSD encoder: 4 + 1 picture buffers per decoder instead of 12, 3 per encoder instead
    // of 6 + a ring of 8, pictures out ~10 ms after the packet, decoders ahead of encoders in the VPU's queue
    bool vpu_direct = false;          // CIX mvx V4L2 only; RK3588 decodes through MPP (vdec.cpp)
    // session priority in the VPU's queue for the direct decoders / OSD encoders (1 high .. 3 low; 0 = preemption).
    // The VPU runs one job at a time, so this decides who waits. 1 / 3 keeps analysis at the camera's rate and
    // ~55 ms behind the camera when the VPU is the limit (pi6: 20 cameras 1080p in and out: 14.8 / 12.5 fps).
    // Equal priorities share the VPU evenly: with spare VPU time the stream gets every frame (16 cameras 1080p:
    // 15 / 15 fps instead of 15 / 13) and pictures reach the analysis ~130 ms after the packet
    int vpu_dec_prio = 1, vpu_enc_prio = 3;
    long sw_max_pixels = 1920L * 1088;
    // annotated video out (osd.hpp): cameras ("2,5" | "all"; empty = AIBOX_OSD_CAMS), RTSP URL template, bitrate
    std::string osd_cams, osd_url;
    int osd_kbps = 0;
    double osd_fps = 0;
    int osd_height = 0;  // output height (width keeps the aspect); 0 = the decoded frame size

    Options() {
        track.track_high_thresh = 0.30f;
        track.track_low_thresh = 0.10f;
        track.new_track_thresh = 0.50f;
        track.match_thresh = 0.80f;
        track.track_buffer = 30;
    }
};

const Options& opts();
extern std::atomic<bool> g_stop;

// One JSON object per stdout line (thread-safe, flushed).
void emit(const json& j);
// stderr + {"t":"log","level":...,"msg":...} on stdout. level: debug (stderr only) | info | warn | error.
void logf(const char* level, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

}  // namespace aibox
