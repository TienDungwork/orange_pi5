// Per-model frame rate on one camera stream (2026-10-23 routing: the camera decodes at the rate of its fastest
// detector; every detector runs on its own share of those frames, e.g. head_det 20 fps + coco6 15 fps = coco6 on
// 3 of every 4 frames).
//
// Credit gate: each frame adds (frame interval x fps) credit, a frame runs the model when the credit reaches
// 1 - slack, which costs 1. Credit is conserved, so the long-run rate is exactly min(fps, frame rate) whatever the
// frame spacing (token bucket of the camera cap, source jitter); the slack only moves the phase, so a model asked
// for the camera's own rate never skips a frame that arrives a little early. The credit is capped so a stalled
// stream does not cause a burst afterwards. Header-only: engine/tests/rate_test.cpp.
#pragma once

#include <algorithm>

namespace aibox {

struct RateGate {
    static constexpr double kSlack = 0.25;  // a frame up to 1/4 interval early still runs
    static constexpr double kMaxCredit = 2.0;  // > 1 - slack + the largest gain of a jittered frame: no credit lost
    double credit = 0, last = -1;

    // t_ms: frame time (monotonic ms); fps <= 0: every frame. Call once per decoded frame of the camera.
    bool due(double t_ms, double fps) {
        if (fps <= 0) {
            last = t_ms;
            credit = 0;
            return true;
        }
        if (last < 0) {  // first frame of the stream (or after a reset): run at once
            last = t_ms;
            credit = 0;
            return true;
        }
        const double dt = std::max(0.0, t_ms - last);
        last = t_ms;
        credit = std::min(credit + dt * fps / 1000.0, kMaxCredit);
        if (credit < 1.0 - kSlack) return false;
        credit -= 1.0;
        return true;
    }
    void reset() { credit = 0; last = -1; }
};

// The rate a detector is gated at on a camera: 0 (every frame) when it asks for the camera's own rate or more — the
// camera's fps cap already paces the stream, and gating a jittered stream at its own rate would drop a frame now and
// then. Otherwise its model_fps.
inline double gate_fps(double model_fps, double cam_fps) {
    if (model_fps <= 0) return 0;
    if (cam_fps > 0 && model_fps >= cam_fps * 0.97) return 0;
    return model_fps;
}

// How long a model's last tracks stand in for it on frames it skips (output as held boxes, see Scheduler::process):
// a little more than two of its own frame intervals, at least 250 ms, at most 2 s.
inline double carry_ms(double fps) {
    if (fps <= 0) return 250.0;
    return std::clamp(2.5 * 1000.0 / fps, 250.0, 2000.0);
}

}  // namespace aibox
