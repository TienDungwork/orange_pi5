// helmet_gate.hpp checks (server_aioc nearSample): cmake --build build --target helmet_gate_test && build/helmet_gate_test
#include <cstdio>

#include "helmet_gate.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            ++fails;                                    \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                   \
            std::printf("\n");                          \
        }                                               \
    } while (0)

int main() {
    const int W = 1920, H = 1080;
    using S = HelmetGate::Step;
    {  // approaching bike: no sample before 3 frames or below 0.22 H; then every 0.1 s, at most 20
        HelmetGate g;
        int samples = 0;
        double t = 0;
        for (int f = 0; f < 200; ++f, t += 50) {  // 20 fps, box grows 2 px a frame from 150 px
            const float h = 150.f + 2.f * float(f);
            const S s = g.offer("a", 500, 300, 700, 300 + h, W, H, t);
            if (f < 2) CHECK(s == S::None, "frame %d sampled before 3 frames", f);
            if (h < 0.22f * H - 10) CHECK(s == S::None, "far bike sampled at h %.0f", h);
            if (s == S::Sample) ++samples;
        }
        CHECK(samples == 20, "approaching: %d samples (want 20)", samples);
    }
    {  // 0.1 s apart at 20 fps = every 2nd frame
        HelmetGate g;
        int s10 = 0;
        for (int f = 0; f < 13; ++f) s10 += g.offer("b", 500, 200, 700, 600, W, H, f * 50.0) == S::Sample;
        CHECK(s10 == 6, "interval: %d samples in 13 frames (frames 2,4,..,12)", s10);
    }
    {  // edge: touching the border = no sample
        HelmetGate g;
        int n = 0;
        for (int f = 0; f < 10; ++f) n += g.offer("c", 1, 200, 300, 600, W, H, f * 100.0) == S::Sample;
        CHECK(n == 0, "edge: %d samples", n);
    }
    {  // receding after samples: window closes once the shrink lasted 0.2 s, closed only once, then nothing
        HelmetGate g;
        double t = 0;
        int samples = 0, closed = 0, after = 0;
        for (int f = 0; f < 10; ++f, t += 100) samples += g.offer("d", 500, 200, 700, 600, W, H, t) == S::Sample;
        for (int f = 0; f < 20; ++f, t += 100) {
            const float h = std::max(100.f, 400.f - 40.f * float(f));
            const S s = g.offer("d", 500, 200, 700, 200 + h, W, H, t);
            closed += s == S::Closed;
            if (closed) after += s == S::Sample;
        }
        CHECK(samples > 0 && closed == 1 && after == 0, "receding: samples %d closed %d after %d", samples, closed, after);
    }
    {  // receding without samples: never closes (nothing to close)
        HelmetGate g;
        double t = 0;
        int closed = 0;
        for (int f = 0; f < 30; ++f, t += 100) {
            const float h = std::max(60.f, 200.f - 10.f * float(f));  // always below 0.22 H
            closed += g.offer("e", 500, 200, 700, 200 + h, W, H, t) == S::Closed;
        }
        CHECK(closed == 0, "no samples: closed %d", closed);
    }
    {  // small boxes (< 64 px) are not sampled, prune forgets idle tracks
        HelmetGate g;
        int n = 0;
        for (int f = 0; f < 10; ++f) n += g.offer("f", 500, 200, 550, 600, W, H, f * 100.0) == S::Sample;
        CHECK(n == 0, "narrow box sampled %d", n);
        g.prune(1e6);
        CHECK(g.size() == 0, "prune left %zu", g.size());
    }
    std::printf(fails ? "helmet_gate_test: %d FAILED\n" : "helmet_gate_test: all passed\n", fails);
    return fails ? 1 : 0;
}
