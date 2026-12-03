// Model declaration ({"cmd":"model",...}, ARCHITECTURE.md §2/§5) and its runtime state.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../json.hpp"
#include "../npu.hpp"

namespace aibox {

struct ModelSpec {
    // type: yolo_det|face_det|embedding|ocr_ctc|classify|plate_det|plate_kpt|plate_ocr|vehicle_attr; stage: frame|crop|lowfps
    std::string id, type, stage = "frame";
    std::map<int, std::string> files;       // batch -> absolute path
    int in_w = 640, in_h = 384;             // defaults by type: face_det 320x320, embedding 112x112
    std::string layout;                     // input.layout NHWC|NCHW ("" = by type: embedding NCHW, else NHWC)
    float mean = 127.5f, std = 127.5f;      // embedding input: (pixel - mean) / std, RGB
    std::string out_format;                 // yolo_det: yolo11_normboxes_int8; face_det: yolov8_face_p1
    int dim = 0;                            // embedding: output.dim (0 = from the graph)
    std::vector<std::string> classes;       // output channel names; channels with the same name are one tracked class
    std::vector<std::string> quality;       // class_quality: per channel "good" | "bad" (e.g. head good/bad): a track's
                                            // box says which one matched it this frame; face crops only on "good"
    std::vector<std::string> crop_of;       // crop stage: run on tracks of these classes
    std::string after;                      // crop stage: input = output of this crop model
    double fps = 2;                         // lowfps stage rate
    std::string runtime = "npu";            // npu: NOE graphs (.cix) | cpu: ONNX Runtime on the CPU (.onnx, cpu_model.hpp)
    int threads = 0;                        // cpu: intra-op threads (0 = --cpu-threads)

    static bool parse(const json& j, ModelSpec& s, std::string& err);
    bool operator==(const ModelSpec& o) const {
        return id == o.id && type == o.type && stage == o.stage && files == o.files && in_w == o.in_w &&
               in_h == o.in_h && layout == o.layout && mean == o.mean && std == o.std && out_format == o.out_format &&
               dim == o.dim && classes == o.classes && quality == o.quality && crop_of == o.crop_of && after == o.after &&
               fps == o.fps && runtime == o.runtime && threads == o.threads;
    }
};

struct OutBuf {
    std::vector<int8_t> data;
    std::atomic<int> refs{0};
};

struct CropItem;  // crop.hpp
class CpuModel;   // cpu_model.hpp

// One per model id. Replaced (not mutated) when the model is re-declared with a different spec.
struct ModelRt {
    ModelSpec spec;
    bool detector = false;            // runs on the NPU at frame/lowfps stage (yolo_det)
    bool crop_npu = false;            // face_det / embedding: real NPU model of the crop pipeline (crop.cpp)
    bool loaded = false;
    std::string error;
    std::shared_ptr<NpuNet> net;      // detectors and crop NPU models
    std::shared_ptr<CpuModel> cpu;    // runtime: cpu (crop stage): ONNX session + its worker thread
    std::atomic<uint64_t> runs{0};    // stub hook invocations (crop / lowfps placeholders)

    // detector scheduling state (scheduler.cpp)
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> free_bufs;
    std::vector<std::vector<uint8_t>> staging;  // max_batch frames each, allocated on first use (lazybuf.hpp)
    std::vector<std::unique_ptr<OutBuf>> outbufs;  // 32 slots; bytes on first claim (claim_lazy)
    std::atomic<size_t> buf_bytes{0};           // staging + output bytes allocated (stat mem.detbuf_mb)
    std::thread gather;
    std::atomic<bool> stop{false};

    // crop NPU model state (crop.cpp): queue under mu, the rest owned by the crop thread
    std::deque<std::shared_ptr<CropItem>> cq;
    int cq_inflight = 0;                        // batches in flight per model (mu), at most --crop-inflight
    std::map<int, double> crop_ms;              // measured NPU ms per graph batch (EMA), crop thread only
    std::atomic<uint64_t> crop_calls{0}, crop_items{0}, crop_out{0}, crop_dropped{0};
    std::atomic<uint64_t> crop_dropped_first{0};  // plate crops: dropped first crops of a vehicle (priority 0)
};

}  // namespace aibox
