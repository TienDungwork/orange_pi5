// CPU model runtime (manifest `runtime: cpu`): crop-stage models that run on the CPU with ONNX Runtime (plain CPU
// execution provider; the box's /usr/share/cix/lib/onnxruntime/libonnxruntime.so.1.22.0), e.g. vehicle_attr
// (car_attr_240_b1.onnx: 86 ms per crop on pi6 with 1 intra-op thread, 59 ms with 2, ~135 MB RSS).
//
//   post worker --push(job)--> bounded queue (--cpu-queue 16; full: drop the oldest retry, else the oldest; never
//     blocks the frame / NPU path) --> one worker thread per model: crop (RGB, resized to the input if needed)
//     -> float (pixel - mean) / std in the model's layout -> Session::Run -> raw float outputs -> done(item, outs)
// One session per model, created at load (the models reply reports its error like an NPU load error). Engines built
// without ONNX Runtime (AIBOX_HAVE_ORT unset, e.g. the fake-NPU build) fail such models with "cpu runtime
// unavailable".
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace aibox {

struct CropItem;  // crop.hpp
struct ModelSpec;  // models/model.hpp

class CpuModel {
public:
    // outs[k] = the k-th output (load order, names()) of one item, raw floats
    using Done = std::function<void(CropItem&, const std::vector<std::vector<float>>& outs)>;
    using Dropped = std::function<void(CropItem&)>;  // never ran (queue full, unloaded)

    // file: .onnx path; threads: intra-op threads (>= 1); queue: bounded job queue. Checks: one float32 input of
    // [1, in_h, in_w, 3] (NHWC, default) or [1, 3, in_h, in_w] (layout NCHW), float32 outputs. null + err on failure.
    static std::shared_ptr<CpuModel> load(const std::string& file, const ModelSpec& s, int threads, int queue,
                                          std::string& err);
    ~CpuModel();
    CpuModel(const CpuModel&) = delete;
    CpuModel& operator=(const CpuModel&) = delete;

    const std::vector<std::string>& names() const { return out_names_; }
    const std::vector<size_t>& sizes() const { return out_sizes_; }  // elements per output (batch 1)

    void start(Done done, Dropped on_drop);  // the worker thread
    void shutdown();                         // stop + join; queued jobs are dropped (Dropped). Idempotent.
    // Queue one crop (img: RGB iw x ih). retry: the track's second try (dropped first when full). Never blocks.
    void push(std::shared_ptr<CropItem> item, bool retry);

    // stats (cumulative since load)
    std::atomic<uint64_t> runs{0}, out{0}, dropped{0}, errors{0};
    std::atomic<uint64_t> run_us{0};  // sum of pre-processing + Session::Run, microseconds
    size_t queued();

private:
    CpuModel();
    void loop();
    bool infer(CropItem& it, std::vector<std::vector<float>>& outs, std::string& err);

    struct Job {
        std::shared_ptr<CropItem> item;
        bool retry = false;
    };
    struct Impl;  // ONNX Runtime objects (cpu_model.cpp)
    std::unique_ptr<Impl> impl_;
    int in_w_ = 0, in_h_ = 0;
    bool nchw_ = false;
    float mean_ = 0, std_ = 255;
    int queue_max_ = 16;
    std::vector<std::string> out_names_;
    std::vector<size_t> out_sizes_;
    std::vector<float> in_buf_;  // worker thread only

    Done done_;
    Dropped dropped_cb_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    bool stop_ = false, started_ = false;
    std::thread th_;
};

}  // namespace aibox
