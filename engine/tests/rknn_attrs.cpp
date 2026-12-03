// Print the input/output tensor attributes of .rknn files (dims, layout, type, quantisation) — debugging aid.
//   g++ -O1 -I../third_party tests/rknn_attrs.cpp -lrknnrt -o rknn_attrs && ./rknn_attrs model.rknn...
#include <cstdio>
#include "rknn/rknn_api.h"

int main(int argc, char** argv) {
    for (int f = 1; f < argc; ++f) {
        rknn_context c = 0;
        if (rknn_init(&c, argv[f], 0, 0, nullptr) != RKNN_SUCC) { std::printf("%s: init failed\n", argv[f]); continue; }
        rknn_input_output_num io{};
        rknn_query(c, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
        std::printf("%s\n", argv[f]);
        for (int kind = 0; kind < 2; ++kind)
            for (uint32_t i = 0; i < (kind ? io.n_output : io.n_input); ++i) {
                rknn_tensor_attr a{};
                a.index = i;
                rknn_query(c, kind ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR, &a, sizeof(a));
                std::printf("  %s%u %s dims=[", kind ? "out" : "in", i, a.name);
                for (uint32_t d = 0; d < a.n_dims; ++d) std::printf("%s%u", d ? "," : "", a.dims[d]);
                std::printf("] fmt=%s type=%s qnt=%s zp=%d scale=%g\n", get_format_string(a.fmt), get_type_string(a.type),
                            get_qnt_type_string(a.qnt_type), a.zp, a.scale);
            }
        rknn_destroy(c);
    }
}
