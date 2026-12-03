// Unit checks of the tracking stage (src/track_stage.hpp): merged vehicle classes (one track and one fixed class per
// vehicle whatever the detector calls it), unmerged classes, same-name channels, hold of missed tracks.
// Build: tests/build_fake.sh (track_stage_test).
#include <cstdio>
#include <set>
#include <vector>

#include "track_stage.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } \
    } while (0)

static const std::vector<std::string> kVeh{"car", "motorbike"};

// a box of w x h at (x, y), moving `vx` px per frame
static Det box(int frame, float x, float y, float w, float h, float vx, float score, int cls) {
    const float x1 = x + vx * frame;
    return {x1, y, x1 + w, y + h, score, cls};
}

struct Run {
    std::vector<std::vector<TrackObj>> frames;
    std::set<int> ids() const {
        std::set<int> s;
        for (auto& f : frames) for (auto& o : f) s.insert(o.track);
        return s;
    }
};

// feeds dets_of(frame) for n frames at 20 fps
template <class F>
static Run run(const Options& o, const std::vector<std::string>& classes, int n, F dets_of) {
    TrackStage<> st(o);
    Run r;
    for (int f = 0; f < n; ++f) r.frames.push_back(st.step(dets_of(f), classes, nullptr, 1000.0 + 50.0 * f, 0.5f, 1920, 1080));
    return r;
}

int main() {
    Options merged;  // default: vehicles merged
    Options per_class;
    per_class.track_merge.clear();

    {   // the detector calls one vehicle car for 6 frames, then motorbike for 6, ...: one track, one class (car: the
        // class when it was first output)
        auto dets = [](int f) { return std::vector<Det>{box(f, 100, 300, 200, 150, 8, 0.8f, (f / 6) % 2)}; };
        Run m = run(merged, kVeh, 40, dets);
        CHECK(m.ids().size() == 1);
        for (auto& fr : m.frames) for (auto& ob : fr) CHECK(ob.cls == 0 && !ob.held);
        CHECK(m.frames.back().size() == 1);
        Run p = run(per_class, kVeh, 40, dets);  // per-class trackers: the flips start other tracks
        CHECK(p.ids().size() >= 2);
    }
    {   // both classes on one vehicle at once: one object (the higher score), class fixed at the first output
        auto dets = [](int f) {
            return std::vector<Det>{box(f, 100, 300, 200, 150, 8, f < 10 ? 0.7f : 0.5f, 1),
                                    box(f, 104, 302, 198, 150, 8, f < 10 ? 0.6f : 0.9f, 0)};
        };
        Run m = run(merged, kVeh, 30, dets);
        CHECK(m.ids().size() == 1);
        for (size_t f = 2; f < m.frames.size(); ++f) {
            CHECK(m.frames[f].size() == 1);
            for (auto& ob : m.frames[f]) CHECK(ob.cls == 1);  // motorbike when first shown, kept when car wins later
        }
        CHECK(m.frames.back()[0].ch == 0);  // the detection matched on that frame was the car one
        Run p = run(per_class, kVeh, 30, dets);
        CHECK(p.frames.back().size() == 2);
    }
    {   // a car and a motorbike side by side (overlap below track_merge_iou): two tracks, each with its class
        auto dets = [](int f) {
            return std::vector<Det>{box(f, 100, 300, 200, 150, 8, 0.8f, 0), box(f, 260, 330, 70, 120, 8, 0.8f, 1)};
        };
        Run m = run(merged, kVeh, 20, dets);
        CHECK(m.ids().size() == 2);
        CHECK(m.frames.back().size() == 2);
        std::set<int> cls;
        for (auto& ob : m.frames.back()) cls.insert(ob.cls);
        CHECK(cls.size() == 2);
    }
    {   // classes outside track_merge keep their own tracker: a rider (person) on a motorbike is two objects
        const std::vector<std::string> coco{"person", "bicycle", "car", "motorbike"};
        auto dets = [](int f) {
            return std::vector<Det>{box(f, 100, 250, 80, 200, 6, 0.8f, 0), box(f, 95, 300, 90, 160, 6, 0.8f, 3)};
        };
        Run m = run(merged, coco, 20, dets);
        CHECK(m.ids().size() == 2);
        CHECK(m.frames.back().size() == 2);
    }
    {   // channels sharing a name (head good / bad): one object, ch = the channel of the kept detection
        const std::vector<std::string> head{"head", "head"};
        auto dets = [](int f) {
            return std::vector<Det>{box(f, 500, 200, 40, 50, 2, 0.6f, 0), box(f, 501, 201, 40, 50, 2, 0.8f, 1)};
        };
        Run m = run(merged, head, 10, dets);
        CHECK(m.ids().size() == 1);
        CHECK(m.frames.back().size() == 1 && m.frames.back()[0].ch == 1 && m.frames.back()[0].cls == 0);
    }
    {   // a glitch: detected 3 frames (output live once), then gone -> held at most 1 frame, not hold_frames
        auto dets = [](int f) { return f < 3 ? std::vector<Det>{box(f, 900, 500, 100, 80, 0, 0.8f, 0)} : std::vector<Det>{}; };
        Run m = run(merged, kVeh, 15, dets);
        int live = 0, held = 0;
        for (auto& fr : m.frames) for (auto& ob : fr) (ob.held ? held : live)++;
        CHECK(live == 1);
        CHECK(held == 1);
    }
    {   // output live for 20 frames, then missed: held hold_frames (8) frames, then gone; back later: same track, class
        auto dets = [](int f) {
            if (f >= 20 && f < 35) return std::vector<Det>{};
            return std::vector<Det>{box(f, 100, 300, 200, 150, 4, 0.8f, f < 20 ? 0 : 1)};
        };
        Run m = run(merged, kVeh, 45, dets);
        int held = 0;
        for (int f = 20; f < 35; ++f) for (auto& ob : m.frames[size_t(f)]) held += ob.held;
        CHECK(held == merged.hold_frames);
        CHECK(m.ids().size() == 1);  // found again within track_buffer (30 frames)
        CHECK(m.frames.back().size() == 1 && m.frames.back()[0].cls == 0 && !m.frames.back()[0].held);
    }
    {   // weak detections (below the new-track threshold) start no track
        auto dets = [](int f) { return std::vector<Det>{box(f, 100, 300, 200, 150, 4, f < 6 ? 0.35f : 0.6f, 0)}; };
        Run m = run(merged, kVeh, 12, dets);
        for (int f = 0; f < 6; ++f) CHECK(m.frames[size_t(f)].empty());
        CHECK(m.frames.back().size() == 1);
    }
    std::printf("%s (%d failures)\n", fails ? "FAILED" : "track_stage_test: all passed", fails);
    return fails ? 1 : 0;
}
