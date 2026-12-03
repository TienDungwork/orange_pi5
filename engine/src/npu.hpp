// NPU wrapper (Rockchip RKNN, RK3588). Each model is an NpuNet with one .rknn graph per batch size (B1/B4/B8...);
// every graph has one RKNN context per job slot (rknn_dup_context, shared weights), slot k pinned to NPU core
// k % 3. Build with -DAIBOX_FAKE_NPU to replace RKNN by a deterministic fake for x86 tests.
//
// The decoders were written for the CIX NOE descriptors of the pi6 box and are kept unchanged, so the RKNN
// affine quantisation (real = (q - zp) * scale) is stored in the NOE convention:
//   output: real = (q + zp') / scale'   with zp' = -zp, scale' = 1 / scale
// Inputs: the .rknn graphs carry their own mean/std (baked in at conversion) and take raw RGB bytes (uint8,
// NHWC); the runtime normalises and quantises. NpuGraph::raw_pixels tells the input packers to pass pixels as is.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

#ifndef AIBOX_FAKE_NPU
#include "rknn/rknn_api.h"
#endif

namespace aibox {

// RKNN contexts per graph (= NPU threads): RK3588 runs best with 3 per core (9 on its 3 cores), see main.cpp
constexpr int kNpuSlots = 12;

// Tensor element types (values of the CIX NOE noe_data_type_t, kept for the decoders).
enum NpuType : int { NT_U8 = 2, NT_S8 = 3, NT_U16 = 4, NT_S16 = 5, NT_U32 = 6, NT_S32 = 7, NT_F32 = 0xb };
int npu_type_bytes(int t);  // 0 = unsupported
const char* npu_type_name(int t);

// What a graph computes: decides the I/O checks at load time and the fake NPU's output.
enum class NpuKind {
    Yolo,       // NHWC uint8 in (raw RGB bytes), int8 [B, 4+N, A] out (yolo11_normboxes_int8)
    FaceDet,    // NHWC 3-channel in of any int type (caller quantises), [B, 20, A] out (yolov8_face_p1)
    Embedding,  // NCHW 3-channel in of any int/f32 type (caller quantises), [B, dim] out
    Pose,       // NHWC uint8 in (raw RGB bytes); outputs read as they are (8/16-bit affine, float16/32 as float32,
                // never requantised): raw keypoint regressions are not [0, 1] scores (plate_kpt, plate.hpp)
};

// One output tensor of a graph. All outputs of a call are stored back to back in the caller's output buffer.
struct NpuOut {
    size_t offset = 0, size = 0;  // bytes in the output buffer
    float scale = 1.f;            // real = (q + zp) / scale
    int zp = 0;
    int type = 3;                 // NT_S8
};

struct NpuGraph {
    int batch = 0;
    size_t in_size = 0, out_size = 0;  // bytes (out_size = all outputs)
    std::vector<NpuOut> outs;          // outs[0] is also described by scale / zp / out_type below
    float scale = 1.f;                 // output dequant: real = (q + zp) / scale
    int zp = 0;
    int in_type = NT_U8, out_type = NT_S8;
    float in_scale = 255.f;            // input quant: q = round(real * in_scale - in_zp)
    int in_zp = 0;
    bool raw_pixels = false;           // input = raw RGB bytes, the graph normalises (RKNN mean/std)
    size_t out_count = 0;              // output elements (all frames)

    // dequantised output element i (any supported output type)
    float out_at(const void* out, size_t i) const;
    int jobs = 1;  // RKNN contexts of this graph: slots 0..jobs-1 can run concurrently (one batch per slot in flight)
    std::mutex slot_mu[kNpuSlots];  // held by the NPU thread using that slot from run() until its fetch() is done
#ifndef AIBOX_FAKE_NPU
    rknn_context ctx[kNpuSlots] = {};
    int ctx_n = 0;
    std::vector<uint8_t> want_float;  // per output: fp16/fp32 graph outputs are read as float32
    std::vector<uint8_t> requant;     // per output: float score read as float32, stored as uint8 (x255) for the decoders
    std::vector<std::vector<float>> fbuf;  // per slot: float staging of requantised outputs
    rknn_tensor_format in_fmt = RKNN_TENSOR_NHWC;
#else
    std::vector<uint8_t> fake_out[kNpuSlots];  // per slot: run() computes, fetch() copies
#endif
};

// Check the RKNN runtime once (version query). Returns false (and err) on failure; every model load then fails.
bool npu_init(std::string& err);
void npu_deinit();

class NpuNet {
public:
    // files: batch -> .rknn path. Yolo: input NHWC uint8 in_w x in_h x 3, output int8; num_classes shapes the fake
    // output. FaceDet/Embedding: input elements in_w x in_h x 3 of any supported type; for Embedding num_classes is
    // the vector dim (fake output). Returns nullptr and sets err on failure (nothing stays loaded).
    // jobs: RKNN contexts per graph (1..4); slot k runs on NPU core k % 3, so --npu-threads 3 keeps all three
    // RK3588 cores busy. Each context holds its own I/O + feature-map buffers (weights are shared).
    static std::shared_ptr<NpuNet> load(const std::map<int, std::string>& files, int in_w, int in_h, int num_classes,
                                        std::string& err, NpuKind kind = NpuKind::Yolo, int jobs = 1);
    ~NpuNet();
    NpuNet(const NpuNet&) = delete;
    NpuNet& operator=(const NpuNet&) = delete;

    NpuGraph& pick(int frames);  // smallest graph with batch >= frames (else the largest)
    const std::map<int, std::unique_ptr<NpuGraph>>& graphs() const { return graphs_; }
    int max_batch() const { return graphs_.rbegin()->first; }
    size_t max_out() const;
    size_t max_in() const;
    // input: g.batch frames, contiguous (only the first g.in_size bytes are read). Thread-safe. Exits the process on
    // RKNN errors (the runner restarts the engine).
    void infer(NpuGraph& g, const void* input, void* out);
    // infer() in two steps on job slot `slot` (< g.jobs): run = set input + execute on the NPU, fetch = copy the
    // outputs out. Different slots may run concurrently from different threads (one RKNN context each).
    void run(NpuGraph& g, int slot, const void* input);
    void fetch(NpuGraph& g, int slot, void* out);

    int in_w = 0, in_h = 0, num_classes = 0;
    NpuKind kind = NpuKind::Yolo;

private:
    NpuNet() = default;
    std::map<int, std::unique_ptr<NpuGraph>> graphs_;
};

}  // namespace aibox
