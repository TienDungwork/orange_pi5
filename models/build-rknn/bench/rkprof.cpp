// rkprof MODEL [CORE]: per-layer RKNN profile (RKNN_QUERY_PERF_DETAIL) + run time, 1 context on 1 core.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include "rknn_api.h"
int main(int argc, char** argv) {
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
    rknn_context ctx;
    if (rknn_init(&ctx, blob.data(), blob.size(), RKNN_FLAG_COLLECT_PERF_MASK, nullptr)) { puts("init fail"); return 1; }
    int core = argc > 2 ? atoi(argv[2]) : 0;
    rknn_set_core_mask(ctx, (rknn_core_mask)(1 << core));
    rknn_input_output_num io{}; rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
    rknn_tensor_attr ia{}; ia.index = 0; rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    size_t n = 1; for (uint32_t i = 0; i < ia.n_dims; ++i) n *= ia.dims[i] > 0 ? ia.dims[i] : 1;
    std::vector<uint8_t> img(n); for (auto& x : img) x = rand() & 255;
    rknn_input in{}; in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC; in.size = n; in.buf = img.data();
    std::vector<rknn_output> out(io.n_output);
    for (int it = 0; it < 5; ++it) {
        rknn_inputs_set(ctx, 1, &in); rknn_run(ctx, nullptr);
        for (auto& o : out) { memset(&o, 0, sizeof(o)); }
        rknn_outputs_get(ctx, io.n_output, out.data(), nullptr); rknn_outputs_release(ctx, io.n_output, out.data());
    }
    rknn_perf_run pr{}; rknn_query(ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof(pr));
    printf("PERF_RUN %lld us\n", (long long)pr.run_duration);
    rknn_perf_detail pd{}; rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd));
    if (pd.perf_data) fwrite(pd.perf_data, 1, pd.data_len, stdout);
    rknn_mem_size ms{}; if (!rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &ms, sizeof(ms)))
        printf("\nMEM weight %u internal %u\n", ms.total_weight_size, ms.total_internal_size);
    rknn_destroy(ctx);
}
