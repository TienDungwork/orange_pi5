// Micro-bench 1 model RKNN: rkbench MODEL THREADS SECONDS [MASKMODE]
// THREADS context, context i chay tren nhan i%3 (MASKMODE=pin) hoac CORE_AUTO (auto).
// Do: inputs_set + rknn_run + outputs_get (u8, khong want_float) moi lan, dau vao ngau nhien.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include "rknn_api.h"

using clk = std::chrono::steady_clock;
static double now_ms() { return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "rkbench MODEL THREADS SECONDS [pin|auto]\n"); return 2; }
    std::string path = argv[1];
    int nt = atoi(argv[2]);
    double secs = atof(argv[3]);
    std::string mode = argc < 5 ? "pin" : argv[4];
    bool pin = mode == "pin";
    std::atomic<int> batch{1};
    std::ifstream f(path, std::ios::binary);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
    std::atomic<bool> go{false}, stop{false};
    std::vector<std::vector<double>> lat(nt);
    std::vector<std::thread> th;
    std::vector<int> ok(nt, 0);
    for (int t = 0; t < nt; ++t) {
        th.emplace_back([&, t] {
            rknn_context ctx;
            if (rknn_init(&ctx, blob.data(), blob.size(), 0, nullptr) != RKNN_SUCC) { fprintf(stderr, "init fail\n"); return; }
            rknn_core_mask m = pin ? (rknn_core_mask)(1 << (t % 3)) : RKNN_NPU_CORE_AUTO;
            if (mode == "all") m = RKNN_NPU_CORE_0_1_2;
            if (mode == "c01") m = RKNN_NPU_CORE_0_1;
            rknn_set_core_mask(ctx, m);
            rknn_input_output_num io{};
            rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
            rknn_tensor_attr ia{}; ia.index = 0;
            rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
            int h = ia.fmt == RKNN_TENSOR_NCHW ? ia.dims[2] : ia.dims[1];
            int w = ia.fmt == RKNN_TENSOR_NCHW ? ia.dims[3] : ia.dims[2];
            int c = ia.fmt == RKNN_TENSOR_NCHW ? ia.dims[1] : ia.dims[3];
            int bs = ia.dims[0] > 0 ? ia.dims[0] : 1; batch = bs;
            if (t == 0) printf("model %s in %dx%dx%d batch %d type %d outs %d\n", path.c_str(), w, h, c, bs, ia.type, io.n_output);
            std::vector<uint8_t> img((size_t)bs * w * h * c);
            for (auto& x : img) x = rand() & 255;
            rknn_input in{}; in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
            in.size = img.size(); in.buf = img.data();
            std::vector<rknn_output> out(io.n_output);
            // zero-copy mode (env RKZC=1): input / outputs in RKNN-allocated memory, no inputs_set / outputs_get copies
            static const bool zc = getenv("RKZC") != nullptr;
            rknn_tensor_mem* imem = nullptr;
            std::vector<rknn_tensor_mem*> omem;
            if (zc) {
                rknn_tensor_attr na{}; na.index = 0;
                rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &na, sizeof(na));
                na.type = RKNN_TENSOR_UINT8; na.fmt = RKNN_TENSOR_NHWC;
                imem = rknn_create_mem(ctx, na.size_with_stride);
                memcpy(imem->virt_addr, img.data(), std::min<size_t>(img.size(), na.size_with_stride));
                rknn_set_io_mem(ctx, imem, &na);
                for (uint32_t i = 0; i < io.n_output; ++i) {
                    rknn_tensor_attr oa{}; oa.index = i;
                    rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &oa, sizeof(oa));
                    rknn_tensor_mem* m = rknn_create_mem(ctx, oa.size_with_stride);
                    rknn_set_io_mem(ctx, m, &oa);
                    omem.push_back(m);
                }
            }
            auto once = [&] {
                if (zc) { rknn_run(ctx, nullptr); return; }
                rknn_inputs_set(ctx, 1, &in);
                rknn_run(ctx, nullptr);
                for (uint32_t i = 0; i < io.n_output; ++i) { memset(&out[i], 0, sizeof(rknn_output)); out[i].want_float = 0; }
                rknn_outputs_get(ctx, io.n_output, out.data(), nullptr);
                rknn_outputs_release(ctx, io.n_output, out.data());
            };
            for (int i = 0; i < 10; ++i) once();
            ok[t] = 1;
            while (!go) std::this_thread::yield();
            while (!stop) { double a = now_ms(); once(); lat[t].push_back(now_ms() - a); }
            rknn_destroy(ctx);
        });
    }
    while (true) { int s = 0; for (int x : ok) s += x; if (s == nt) break; std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    double t0 = now_ms(); go = true;
    std::this_thread::sleep_for(std::chrono::milliseconds((int)(secs * 1000)));
    stop = true; double t1 = now_ms();
    for (auto& x : th) x.join();
    std::vector<double> all; for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end());
    auto p = [&](double q) { return all.empty() ? 0 : all[std::min(all.size() - 1, (size_t)(q * all.size()))]; };
    double cps = all.size() / ((t1 - t0) / 1000.0);
    printf("RESULT b%d threads %d %s | %.1f calls/s | %.1f items/s | call ms p50 %.2f p90 %.2f | per-item ms %.2f\n",
           batch.load(), nt, mode.c_str(), cps, cps * batch.load(), p(0.5), p(0.9), p(0.5) / batch.load());
    return 0;
}
