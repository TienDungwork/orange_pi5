// NV12 helpers (image.hpp): region / resize / BGR0 from NV12 must equal converting the whole frame to RGB first and
// using the RGB helpers; with --vpu <frame.nv12> <frame.rgb> <w> <h> also compares against the VPU's own RGB24 output
// of the same frame (engine/tools/vdecbench --dump).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "image.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static std::vector<uint8_t> load(const char* p, size_t n) {
    std::vector<uint8_t> b(n);
    FILE* f = std::fopen(p, "rb");
    if (!f || std::fread(b.data(), 1, n, f) != n) { std::printf("cannot read %s\n", p); std::exit(2); }
    std::fclose(f);
    return b;
}

int main(int argc, char** argv) {
    std::mt19937 rng(7);
    for (auto [w, h] : {std::pair{64, 36}, {1920, 1080}, {1280, 720}, {320, 180}}) {
        std::vector<uint8_t> nv(nv12_bytes(w, h));
        for (auto& b : nv) b = uint8_t(rng());
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        nv12_to_rgb(nv.data(), w, h, 0, 0, w, h, rgb.data(), w * 3);
        // region
        const int x0 = w / 5 | 1, y0 = h / 7 | 1, rw = w / 3, rh = h / 4;  // odd origin: chroma pairing
        std::vector<uint8_t> a, b;
        copy_region_nv12(nv.data(), w, h, x0, y0, rw, rh, a);
        copy_region_rgb(rgb.data(), w, x0, y0, rw, rh, b);
        CHECK(a == b, "region %dx%d", w, h);
        // resize: generic bilinear and the exact 2x box path
        for (auto [dw, dh] : {std::pair{w / 6, h / 6}, {w / 2, h / 2}, {320, 180}}) {
            if (dw < 2 || dh < 2) continue;
            std::vector<uint8_t> ra(size_t(dw) * dh * 3), rb(ra.size());
            resize_nv12_rgb(nv.data(), w, h, ra.data(), dw * 3, dw, dh);
            resize_rgb(rgb.data(), w, h, rb.data(), dw * 3, dw, dh);
            CHECK(ra == rb, "resize %dx%d -> %dx%d", w, h, dw, dh);
        }
        // BGR0
        std::vector<uint8_t> bg(size_t(w) * h * 4);
        nv12_to_bgr0(nv.data(), w, h, bg.data(), w * 4);
        bool ok = true;
        for (size_t i = 0; i < size_t(w) * h && ok; ++i)
            ok = bg[i * 4] == rgb[i * 3 + 2] && bg[i * 4 + 1] == rgb[i * 3 + 1] && bg[i * 4 + 2] == rgb[i * 3] && bg[i * 4 + 3] == 0;
        CHECK(ok, "bgr0 %dx%d", w, h);
    }
    // known colours (BT.601 limited): black, white, mid grey, saturated red
    {
        const int w = 2, h = 2;
        auto px = [&](uint8_t Y, uint8_t U, uint8_t V) {
            std::vector<uint8_t> nv = {Y, Y, Y, Y, U, V};
            std::vector<uint8_t> o(12);
            nv12_to_rgb(nv.data(), w, h, 0, 0, w, h, o.data(), w * 3);
            return std::vector<int>{o[0], o[1], o[2]};
        };
        CHECK((px(16, 128, 128) == std::vector<int>{0, 0, 0}), "black");
        CHECK((px(235, 128, 128) == std::vector<int>{255, 255, 255}), "white");
        CHECK((px(126, 128, 128) == std::vector<int>{128, 128, 128}), "grey");
        auto r = px(81, 90, 240);
        CHECK(r[0] >= 250 && r[1] <= 3 && r[2] <= 3, "red %d %d %d", r[0], r[1], r[2]);
    }
    if (argc == 6 && !std::strcmp(argv[1], "--vpu")) {
        const int w = std::atoi(argv[4]), h = std::atoi(argv[5]);
        auto nv = load(argv[2], nv12_bytes(w, h));
        auto vr = load(argv[3], size_t(w) * h * 3);
        std::vector<uint8_t> rgb(vr.size());
        nv12_to_rgb(nv.data(), w, h, 0, 0, w, h, rgb.data(), w * 3);
        int mx = 0;
        double sum = 0;
        for (size_t i = 0; i < rgb.size(); ++i) {
            const int d = std::abs(int(rgb[i]) - int(vr[i]));
            mx = std::max(mx, d);
            sum += d;
        }
        std::printf("vs VPU RGB24: mean abs %.4f, max %d\n", sum / rgb.size(), mx);
        CHECK(mx <= 2, "VPU colour mismatch max %d", mx);
    }
    std::printf(fails ? "nv12_test: %d FAILED\n" : "nv12_test: all ok\n", fails);
    return fails ? 1 : 0;
}
