// Helmet / rider sampling policy of the engine (header-only: engine/tests/helmet_gate_test.cpp): server_aioc's
// "near the camera" window (violation_tracker.cpp nearSample, vd-notes/server_aioc_spec.md §3.3), per motorbike track:
//  - a track is sampled only after it was seen on min_frames (3) frames, with a box >= min_px (64) on both sides,
//    not touching the frame border (<= edge_px, 2 px);
//  - h = EMA of the box height (alpha 0.4), max_h = the largest h so far. h < keep_ratio (0.85) x max_h = moving away:
//    once samples were taken and the shrink lasted shrink_ms (0.2 s), the window closes for good (closed event);
//  - otherwise a sample when h >= near_ratio (0.22) x frame height, fewer than max_samples (20) were taken and the
//    last one is >= interval_ms (0.1 s) old.
// The core votes over the samples (rider count, no helmet) and decides; the engine only picks the frames.
#pragma once

#include <algorithm>
#include <map>
#include <string>

namespace aibox {

struct HelmetPolicy {
    int min_frames = 3;
    float min_px = 64;
    float edge_px = 2;
    float alpha = 0.4f;
    float keep_ratio = 0.85f;
    double shrink_ms = 200;
    float near_ratio = 0.22f;
    int max_samples = 20;
    double interval_ms = 100;
    double prune_ms = 10000;  // forget a track this long after it was last seen
};

class HelmetGate {
public:
    enum class Step { None, Sample, Closed };

    explicit HelmetGate(HelmetPolicy p = {}) : p_(p) {}

    // One frame of a motorbike track (detection box in frame pixels, frame fw x fh, mono ms). Sample = take a sample
    // of this frame; Closed = the window just closed (once per track, only after samples were taken).
    Step offer(const std::string& key, float x1, float y1, float x2, float y2, int fw, int fh, double now) {
        T& t = tracks_[key];
        t.seen = now;
        ++t.frames;
        if (t.closed || t.frames < p_.min_frames) return Step::None;
        if (x1 <= p_.edge_px || y1 <= p_.edge_px || x2 >= float(fw) - p_.edge_px || y2 >= float(fh) - p_.edge_px)
            return Step::None;
        const float bh = y2 - y1;
        t.h = t.h <= 0 ? bh : t.h + p_.alpha * (bh - t.h);
        t.max_h = std::max(t.max_h, t.h);
        if (t.h < p_.keep_ratio * t.max_h) {  // moving away
            if (t.shrink0 < 0) t.shrink0 = now;
            if (t.samples > 0 && now - t.shrink0 >= p_.shrink_ms) {
                t.closed = true;
                return Step::Closed;
            }
            return Step::None;
        }
        t.shrink0 = -1;
        if (x2 - x1 < p_.min_px || bh < p_.min_px) return Step::None;
        if (t.h < p_.near_ratio * float(fh) || t.samples >= p_.max_samples) return Step::None;
        if (t.samples > 0 && now - t.last < p_.interval_ms) return Step::None;
        ++t.samples;
        t.last = now;
        return Step::Sample;
    }

    int samples(const std::string& key) const {
        auto it = tracks_.find(key);
        return it == tracks_.end() ? 0 : it->second.samples;
    }

    void prune(double now) {
        for (auto it = tracks_.begin(); it != tracks_.end();)
            it = now - it->second.seen > p_.prune_ms ? tracks_.erase(it) : std::next(it);
    }

    size_t size() const { return tracks_.size(); }

private:
    struct T {
        int frames = 0, samples = 0;
        float h = 0, max_h = 0;
        double shrink0 = -1, last = 0, seen = 0;
        bool closed = false;
    };
    HelmetPolicy p_;
    std::map<std::string, T> tracks_;
};

}  // namespace aibox
