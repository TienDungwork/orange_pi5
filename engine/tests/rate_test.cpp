// Per-model frame gate (rate.hpp): one decoded stream, each detector at its own rate.
//   tests/build_fake.sh builds it as build-fake/rate_test (header only, no NPU)
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rate.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// frames at `cam_fps` for `secs` (optional +-jitter ms), model at `fps` -> pattern of runs
static std::vector<int> run(double cam_fps, double fps, double secs, double jitter_ms = 0, unsigned seed = 1) {
    RateGate g;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> j(-jitter_ms, jitter_ms);
    std::vector<int> out;
    const int n = int(std::lround(cam_fps * secs));
    for (int i = 0; i < n; ++i) out.push_back(g.due(1000.0 + i * 1000.0 / cam_fps + (jitter_ms > 0 ? j(rng) : 0), fps));
    return out;
}

static int count(const std::vector<int>& v) { int n = 0; for (int x : v) n += x; return n; }
static int longest(const std::vector<int>& v, int val) {
    int best = 0, cur = 0;
    for (int x : v) { cur = x == val ? cur + 1 : 0; best = cur > best ? cur : best; }
    return best;
}

int main() {
    {  // face 20 + person 15 on one 20 fps stream: person on 3 of every 4 frames
        auto r = run(20, 15, 100);
        CHECK(std::abs(count(r) - 1500) <= 1, "15 of 20 fps: %d runs in 100 s", count(r));
        CHECK(longest(r, 0) == 1, "never two skipped frames in a row (%d)", longest(r, 0));
        CHECK(r[0] == 1, "first frame runs");
        bool every4 = true;  // steady state: exactly 3 runs in every window of 4 frames
        for (size_t i = 4; i + 4 <= r.size(); ++i)
            every4 = every4 && count(std::vector<int>(r.begin() + long(i), r.begin() + long(i) + 4)) == 3;
        CHECK(every4, "3 of every 4 consecutive frames");
    }
    {  // same rate as the camera: not gated at all (gate_fps 0), the camera fps cap paces the stream
        CHECK(gate_fps(20, 20) == 0 && gate_fps(19.5, 20) == 0 && gate_fps(25, 20) == 0, "model at the camera rate");
        CHECK(gate_fps(15, 20) == 15 && gate_fps(2, 0) == 2 && gate_fps(0, 20) == 0, "model below the camera rate");
        auto r = run(20, gate_fps(20, 20), 60, 8.0);
        CHECK(count(r) == int(r.size()), "20 of 20 fps with +-8 ms jitter: %d of %zu", count(r), r.size());
        auto r1 = run(20, 20, 60, 3.0);  // gated anyway (camera cap unknown): small jitter still every frame
        CHECK(count(r1) == int(r1.size()), "gated 20 of 20 fps with +-3 ms jitter: %d of %zu", count(r1), r1.size());
        auto r2 = run(15, 20, 60, 5.0);  // model faster than the stream: every frame
        CHECK(count(r2) == int(r2.size()), "model 20 on a 15 fps stream: every frame (%d of %zu)", count(r2), r2.size());
    }
    {  // fps <= 0 = every frame
        auto r = run(25, 0, 10);
        CHECK(count(r) == int(r.size()), "fps 0: every frame");
    }
    {  // lowfps 2 on 20, fire 15 on 20, 10 on 25, 5 on 20
        CHECK(std::abs(count(run(20, 2, 100)) - 200) <= 1, "2 of 20 fps: %d", count(run(20, 2, 100)));
        CHECK(std::abs(count(run(25, 10, 100)) - 1000) <= 1, "10 of 25 fps: %d", count(run(25, 10, 100)));
        CHECK(std::abs(count(run(20, 5, 100)) - 500) <= 1, "5 of 20 fps: %d", count(run(20, 5, 100)));
        auto r = run(20, 15, 100, 10.0, 7);  // jittered stream: still the asked rate on average
        CHECK(std::abs(count(r) - 1500) <= 3, "15 of 20 fps, +-10 ms jitter: %d", count(r));
    }
    {  // 25 fps source capped to 20 by the camera token bucket (irregular spacing 40/40/40/80 ms), person at 15
        RateGate g;
        int runs = 0, frames = 0;
        double t = 1000;
        for (int i = 0; i < 2000; ++i) {
            t += (i % 4 == 3) ? 80.0 : 40.0;  // 4 frames per 200 ms = 20 fps
            ++frames;
            runs += g.due(t, 15);
        }
        CHECK(std::abs(runs - 1500) <= 2, "15 of an irregular 20 fps stream: %d of %d", runs, frames);
    }
    {  // stall: a 3 s gap gives at most one extra run (credit capped), no burst
        RateGate g;
        double t = 0;
        for (int i = 0; i < 40; ++i) g.due(t += 50, 15);
        t += 3000;
        int burst = 0;
        for (int i = 0; i < 4; ++i) burst += g.due(t += 50, 15);
        CHECK(burst <= 4 && burst >= 3, "after a stall: %d runs in 4 frames", burst);
        // reset: next frame runs at once
        g.reset();
        CHECK(g.due(t += 1, 15), "reset gate runs the next frame");
    }
    {  // time going backwards (clock step) never runs extra frames
        RateGate g;
        int runs = 0;
        double t = 10000;
        for (int i = 0; i < 100; ++i) { t += (i == 50) ? -500 : 50; runs += g.due(t, 10); }
        CHECK(runs <= 52 && runs >= 48, "clock step back: %d runs in 100 frames at 10 of 20 fps", runs);
    }
    {  // carry window
        CHECK(carry_ms(15) == 250.0, "carry 15 fps %.0f ms", carry_ms(15));
        CHECK(carry_ms(5) == 500.0, "carry 5 fps %.0f ms (2.5 intervals)", carry_ms(5));
        CHECK(carry_ms(1) == 2000.0, "carry capped at 2 s");
        CHECK(carry_ms(100) == 250.0, "carry at least 250 ms");
        CHECK(carry_ms(0) == 250.0, "carry for every-frame models");
    }
    std::printf(fails ? "rate_test: %d FAILED\n" : "rate_test: all passed\n", fails);
    return fails ? 1 : 0;
}
