// NPU memory of RKNN graphs as the engine loads them: one rknn_init (weights + internal buffers) and N-1
// rknn_dup_context (shared weights, own internal buffers). Prints RKNN_QUERY_MEM_SIZE per model.
//   g++ -O2 -std=c++17 -Ithird_party/rknn tests/rknn_mem.cpp -lrknnrt -o rknn_mem && ./rknn_mem 9 a.rknn b.rknn ...
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "rknn_api.h"

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: rknn_mem CONTEXTS model.rknn ...\n"); return 1; }
    const int n = std::atoi(argv[1]);
    std::printf("model | weight MB | internal MB per context | total MB with %d contexts\n", n);
    double all = 0;
    for (int a = 2; a < argc; ++a) {
        std::ifstream f(argv[a], std::ios::binary);
        std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        rknn_context ctx = 0;
        if (rknn_init(&ctx, buf.data(), uint32_t(buf.size()), 0, nullptr) != RKNN_SUCC) { std::printf("%s | init failed\n", argv[a]); continue; }
        rknn_mem_size m{};
        rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &m, sizeof(m));
        const double w = m.total_weight_size / 1048576.0, in = m.total_internal_size / 1048576.0, tot = w + n * in;
        all += tot;
        std::printf("%s | %.1f | %.1f | %.1f\n", argv[a], w, in, tot);
        rknn_destroy(ctx);
    }
    std::printf("all | | | %.1f\n", all);
    return 0;
}
