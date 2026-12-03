// Model scheduler: model registry, per-model gather threads (dynamic batching over the model's B1/B2/B4/B8 graphs),
// one NPU thread, post workers (decode + NMS -> per (camera, class) ByteTrack -> "boxes"), the face crop pipeline
// (crop.cpp: face_det -> embedding, batched on the NPU thread behind detector batches), crop/lowfps stub hooks and
// runtime cpu crop models (cpu_model.hpp: own worker thread; vehicle_attr once per car track, attr_gate.hpp).
//
//   camera reader --on_frame--> letterbox per input size, Job{needs: frame-stage detectors + due lowfps detectors}
//     -> camera FIFO (--queue-depth, drop oldest untaken)
//   gather[model] --take--> staging batch --ready queue--> NPU thread --PostItem--> post worker (fixed per camera)
//   post worker: decode this model's part of the job; when every needed model is done, jobs are emitted in frame order.
#pragma once

#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "camera.hpp"
#include "crop.hpp"
#include "models/model.hpp"

namespace aibox {

class PostWorker;

class Scheduler : public FrameSink {
public:
    explicit Scheduler(const Options& o);
    ~Scheduler() override;
    void set_cameras(CameraRegistry* reg) { cams_ = reg; }
    void start();
    void stop();
    void release_models();  // after stop(): drop every model (unloads NPU graphs)

    // {"cmd":"model",...}: load / reload / no-op if unchanged; always answers with a "models" message.
    void upsert_model(const json& cmd);
    // {"cmd":"unload","id":model}: drop a model no camera uses any more (its NPU contexts / weights are freed once
    // in-flight batches finish); refused (warn, models message unchanged) while a camera still lists it
    void unload_model(const std::string& id);
    json models_msg();
    // {"cmd":"embed","req","path","model"} -> {"t":"embed","req","ok",("vec"|"error")}. Errors are answered at
    // once; otherwise null is returned and the crop thread emits the answer after face_det + embedding ran.
    json embed(const json& cmd);
    std::shared_ptr<ModelRt> model(const std::string& id);

    void on_frame(const std::shared_ptr<Camera>& cam, const FramePtr& fr) override;
    void sweep();  // periodic (watchdog thread): complete jobs stuck waiting for a model that disappeared

    // stats
    // cam_ms: NPU run time per camera, cumulative (each batch's run time split evenly over its frames / crops; the
    // stat line scales them to busy_ms, which counts the overlapping batches of the NPU threads once)
    struct NpuStats { double busy_ms = 0; uint64_t calls = 0, frames = 0; std::map<std::string, double> cam_ms; };
    NpuStats npu_stats();
    std::vector<double> take_latencies();
    json hook_runs();
    json mem_stats();  // queue / map sizes for the stat line (memory diagnostics)  // placeholder (stub) model id -> hook invocations since start
    // crop pipeline: {"queued","dropped","busy_ms"} cumulative + "models": {id: {calls, items, out, dropped, queue}}
    json crop_stats();
    void add_latencies(std::vector<double>& v);

private:
    friend class PostWorker;
    struct Pick { std::shared_ptr<Camera> cam; JobPtr job; };
    struct BatchJob { std::shared_ptr<ModelRt> m; int buf = 0; std::vector<Pick> picks; };

    void gather_loop(std::shared_ptr<ModelRt> m);
    void npu_loop(int slot);
    // An NPU thread starts / ends executing a batch. NPU time is attributed to what is executing: wall time while
    // k batches run is split 1/k each, so the detector / crop shares (and npu_.busy_ms = time anything runs) are not
    // double counted when NPU threads overlap. crop: a crop batch, else a detector batch.
    void hw_begin(bool crop, int core);
    void hw_end(bool crop, int core);
    void hw_advance(double now);  // acc_mu_ held
    void skip(const std::shared_ptr<Camera>& cam, const JobPtr& job, const std::string& model_id);
    void stop_model(const std::shared_ptr<ModelRt>& m);

    // crop pipeline (crop.cpp)
    void crop_loop();
    void crop_push(const std::shared_ptr<ModelRt>& m, std::shared_ptr<CropItem> it);
    bool crop_dispatch(const std::shared_ptr<ModelRt>& m, double now);  // true = a batch went to the NPU queue
    void crop_finish(CropBatch& b);
    void crop_face(ModelRt& m, CropBatch& b, int i);
    void crop_embedding(ModelRt& m, CropBatch& b, int i);
    void crop_plate_det(ModelRt& m, CropBatch& b, int i);    // best plate -> plate_ocr models chained after it
    void crop_plate_kpt(ModelRt& m, CropBatch& b, int i);    // plate corners -> warped plate -> same plate_ocr chain
    // a located plate (box x1..y2 in vehicle-crop pixels; ocr_img = the OCR input ow x oh, empty = cut the box) ->
    // every plate_ocr model with after = this model's id (none: attr kind "plate_det")
    void plate_forward(ModelRt& m, CropItem& it, int x1, int y1, int x2, int y2, std::vector<uint8_t> ocr_img, int ow,
                       int oh);
    void crop_plate_ocr(ModelRt& m, CropBatch& b, int i);    // characters -> text -> attr kind "plate"
    void crop_vehicle_attr(ModelRt& m, CropBatch& b, int i);  // attr kind "vehicle_attr"
    void crop_classify(ModelRt& m, CropBatch& b, int i);      // bike filter -> helmet detector / attr kind "helmet"
    void crop_helmet(ModelRt& m, CropBatch& b, int i);        // heads -> attr kind "helmet"
    void helmet_emit(const std::string& model_id, CropItem& it, json heads);
    // attr kind "vehicle_attr" of one crop (NPU crop thread or a CPU model's worker); stores the conf for the gate
    void vehicle_attr_emit(const std::string& model_id, CropItem& it, json a);
    bool cpu_load(ModelRt& m);  // runtime cpu: ONNX session + worker thread (cpu_model.hpp)
    void embed_begin(const json& cmd);
    void embed_reply(const CropItem& it, bool ok, const std::string& err, const std::vector<float>* vec);
    bool cam_alive(const std::string& id);

    const Options& o_;
    CameraRegistry* cams_ = nullptr;

    std::mutex models_mu_;
    std::map<std::string, std::shared_ptr<ModelRt>> models_;

    std::mutex rq_mu_;
    std::condition_variable rq_cv_;
    std::deque<BatchJob> ready_;
    // NPU state for work-conserving batching: while the NPU is busy (a batch running or queued) a partial detector
    // batch could not start any earlier, so the gather thread keeps filling it (up to --batch-wait-max-ms).
    std::atomic<int> npu_running_{0};  // NPU threads holding a batch (picked, not yet executed)
    // detector / crop NPU time, exponentially decayed over ~1 s, and the batches executing now (acc_mu_)
    std::mutex acc_mu_;
    double det_acc_ = 0, crop_acc_ = 0, acc_t_ = 0, hw_t_ = 0;
    int hw_det_ = 0, hw_crop_ = 0;
    int hw_core_[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // RK3588: batches executing per NPU core (acc_mu_)
    std::atomic<int> ready_n_{0};
    std::vector<std::thread> npu_threads_;
    std::deque<std::shared_ptr<CropBatch>> crop_ready_;  // rq_mu_: crop batches, run when ready_ is empty

    std::mutex crop_mu_;
    std::condition_variable crop_cv_;
    std::deque<std::shared_ptr<CropBatch>> crop_done_;
    std::deque<json> embed_reqs_;
    bool crop_kick_ = false, crop_stop_ = false;
    std::thread crop_thread_;
    std::atomic<uint64_t> crop_queued_{0}, crop_dropped_{0};
    // Face-crop back-off per track: consecutive face-detector runs on its crops that found no usable face.
    // The next crop of such a track waits crop_interval * 2^misses (capped at --crop-backoff-max); a face resets it.
    // In a crowd most people face away: 96 % of the crops found no face and starved the NPU queue.
    std::mutex miss_mu_;
    std::unordered_map<std::string, std::pair<int, double>> crop_miss_;  // cam/cls/track -> (misses, last update ms)
    double miss_prune_t_ = 0;  // miss_mu_
    // vehicle_attr crops held by the once-per-track gates of every camera (attr_gate.hpp; capped --vehicle-attr-held)
    std::atomic<int> attr_held_{0};
public:
    int crop_misses(const std::string& key, double now);
    void crop_result(const std::string& key, bool face, double now);
private:
    double crop_busy_ms_ = 0;  // st_mu_

    std::vector<std::unique_ptr<PostWorker>> workers_;

    std::mutex st_mu_;
    NpuStats npu_;
    std::vector<double> lat_ms_;
    bool started_ = false;
};

}  // namespace aibox
