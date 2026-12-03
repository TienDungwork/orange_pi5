#include "stub.hpp"

#include <cstdio>

namespace aibox {

bool stub_load(ModelRt& m) {
    if (m.spec.files.empty()) { m.error = "no files"; return false; }
    for (auto& [b, path] : m.spec.files) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { m.error = "file not found: " + path; return false; }
        std::fclose(f);
    }
    return true;
}

std::vector<json> stub_run_crop(ModelRt& m, const std::string&, int, const uint8_t*, int, int, const Det&) {
    ++m.runs;
    return {};
}

std::vector<json> stub_run_frame(ModelRt& m, const std::string&, const uint8_t*, int, int) {
    ++m.runs;
    return {};
}

}  // namespace aibox
