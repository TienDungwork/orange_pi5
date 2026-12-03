// On the box: one 640x384 RGB frame (raw bytes) through the engine's own NPU wrapper + yolo11_dfl_int8 decoder.
// Debugging aid to compare graphs (e.g. INT8 vs hybrid) exactly as the engine runs them.
//   g++ -O2 -std=c++17 -Isrc -Ithird_party tests/rknn_det_check.cpp src/npu.cpp src/models/yolo_det.cpp \
//       src/models/model.cpp -lrknnrt -lpthread -o rknn_det_check
//   ./rknn_det_check model.rknn frame_640x384.rgb [conf] [slot]   (slot -1: 3 threads x 200 runs, all slots at once)
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "models/yolo_det.hpp"

namespace aibox {  // engine globals the linked sources expect (main.cpp is not linked)
static Options g_o;
const Options& opts() { return g_o; }
std::atomic<bool> g_stop{false};
void emit(const json&) {}
void logf(const char*, const char* f, ...) { (void)f; }
}  // namespace aibox

using namespace aibox;

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: rknn_det_check model.rknn frame.rgb [conf] [slot]\n"); return 1; }
    const float conf = argc > 3 ? std::atof(argv[3]) : 0.4f;
    const int slot = argc > 4 ? std::atoi(argv[4]) : 0;
    std::string err;
    if (!npu_init(err)) { std::printf("npu_init: %s\n", err.c_str()); return 1; }
    auto net = NpuNet::load({{1, argv[1]}}, 640, 384, 2, err, NpuKind::Yolo, 3);
    if (!net) { std::printf("load: %s\n", err.c_str()); return 1; }
    NpuGraph& g = net->pick(1);
    std::vector<uint8_t> in(g.in_size), out(g.out_size);
    FILE* f = std::fopen(argv[2], "rb");
    if (!f || std::fread(in.data(), 1, in.size(), f) != in.size()) { std::printf("bad frame\n"); return 1; }
    std::fclose(f);
    if (slot < 0) {  // concurrency: every slot from its own thread; each result must equal the single-thread one
        net->run(g, 0, in.data());
        net->fetch(g, 0, out.data());
        int bad[3] = {0, 0, 0};
        std::vector<std::thread> th;
        for (int t = 0; t < 3; ++t)
            th.emplace_back([&, t] {
                std::vector<uint8_t> o(g.out_size);
                for (int k = 0; k < 200; ++k) {
                    std::lock_guard<std::mutex> sl(g.slot_mu[t]);
                    net->run(g, t, in.data());
                    net->fetch(g, t, o.data());
                    bad[t] += o != out;
                }
            });
        for (auto& x : th) x.join();
        std::printf("concurrent: differing results per slot %d %d %d (of 200)\n", bad[0], bad[1], bad[2]);
        return 0;
    }
    net->run(g, slot, in.data());
    net->fetch(g, slot, out.data());
    int bi, ci;
    const int A = yolo_anchors(g, 2);
    if (!yolo_dfl_outs(g, 2, A, bi, ci)) { std::printf("outputs?\n"); return 1; }
    const NpuOut &bq = g.outs[size_t(bi)], &cq = g.outs[size_t(ci)];
    int n3 = 0, mx = 0;
    for (size_t i = 0; i < cq.size; ++i) {
        const int q = cq.type == NT_U8 ? out[cq.offset + i] : int(int8_t(out[cq.offset + i]));
        mx = std::max(mx, q);
        n3 += (q + cq.zp) / cq.scale >= 0.3f;
    }
    std::printf("cls type %s scale %.4g zp %d: max %.3f, >= 0.3: %d\n", npu_type_name(cq.type), cq.scale, cq.zp,
                (mx + cq.zp) / cq.scale, n3);
    std::vector<Det> dets;
    yolo_dfl_decode(reinterpret_cast<const int8_t*>(out.data() + bq.offset), bq, out.data() + cq.offset, cq, A, 2, 640, 384,
                    conf, 0.45f, {}, make_letterbox(640, 384, 640, 384), 640, 384, dets);
    for (auto& d : dets) std::printf("  %s %.2f [%.0f %.0f %.0f %.0f]\n", d.cls ? "smoke" : "fire", d.score, d.x1, d.y1, d.x2, d.y2);
    return 0;
}
