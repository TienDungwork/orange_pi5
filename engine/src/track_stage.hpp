// Tracking stage of one detector on one camera: the frame's detections -> tracker(s) -> output objects (min hits,
// hold of briefly-missed tracks, display hysteresis, One-Euro smoothing, one reported class per track).
// Shared by the scheduler's post worker and engine/tests/track_replay.cpp, so a replay runs the engine's own logic.
//
// Classes listed in Options::track_merge (vehicles: car / motorbike / bus / truck / bicycle) share one tracker per
// detector: the detector often calls one vehicle "car" on one frame and "motorbike" on the next, or both at once (its
// NMS is per class). Per-class trackers then gave one vehicle two simultaneous tracks or a new id at every class
// flip. Within a merged group, detections of different classes overlapping by >= track_merge_iou are one object
// (the higher score is kept), and each track reports one class for its whole life: the class with the highest summed
// detection score at the moment the track is first output (consumers key tracks by class + id).
#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bytetrack.hpp"
#include "common.hpp"
#include "smooth.hpp"

namespace aibox {

// One output object of a frame, in decoded-frame pixels clamped to the frame.
struct TrackObj {
    std::array<float, 4> box{};  // smoothed display box
    std::array<float, 4> raw{};  // tracker box: this frame's detection, or the predicted position when held
    int track = 0;
    int cls = 0;                 // reported class: the first channel of that name (fixed for the track's life)
    int ch = -1;                 // channel of this frame's matched detection (-1 when held)
    float score = 0;
    bool held = false;           // no detection this frame (a briefly-missed track at its predicted position)
};

// The engine's "boxes" object of a track (engine/README.md). cx/cy: centre of the tracker's own box (no display
// smoothing): rules test it against lines and zones, so they react when the object does, not when the smoothed box
// catches up (~0.2-0.4 s later). rx..rh (live tracks): this frame's detection box (event images are drawn on this
// frame: no smoothing lag).
inline json track_json(const TrackObj& t, const std::string& cls, int sw, int sh) {
    const auto& b = t.box;
    const auto& r = t.raw;
    json o = {{"x", r4(b[0] / sw)}, {"y", r4(b[1] / sh)}, {"w", r4((b[2] - b[0]) / sw)}, {"h", r4((b[3] - b[1]) / sh)},
              {"cx", r4((r[0] + r[2]) / 2 / sw)}, {"cy", r4((r[1] + r[3]) / 2 / sh)}, {"cls", cls},
              {"conf", r2(t.score)}, {"track", t.track}, {"held", t.held}};
    if (!t.held) {
        o["rx"] = r4(r[0] / sw); o["ry"] = r4(r[1] / sh);
        o["rw"] = r4((r[2] - r[0]) / sw); o["rh"] = r4((r[3] - r[1]) / sh);
    }
    return o;
}

// Builds a stage's tracker (a replay specializes it to compare other trackers on the same input).
template <class Tracker>
struct TrackerOf {
    static std::unique_ptr<Tracker> make(const Options& o) { return std::make_unique<Tracker>(o.track); }
};

template <class Tracker = bt::BYTETracker>
class TrackStage {
public:
    explicit TrackStage(const Options& o) : o_(o) {}

    // dets: one frame of the detector (any order); classes: its channel names (channels sharing a name are one
    // class); allowed: class names to track (null = all); conf: the camera's display threshold (a track is output
    // once its score reached it). Objects come out group by group, live tracks first, then held ones.
    std::vector<TrackObj> step(const std::vector<Det>& dets, const std::vector<std::string>& classes,
                               const std::vector<std::string>* allowed, double now_ms, float conf, int sw, int sh) {
        std::vector<TrackObj> out;
        std::map<std::string, std::vector<int>> groups;  // group key -> member classes (first channel of each name)
        for (int k = 0; k < int(classes.size()); ++k) {
            if (canon(classes, k) != k) continue;
            if (allowed && std::find(allowed->begin(), allowed->end(), classes[k]) == allowed->end()) continue;
            groups[merged(classes[k]) ? std::string("+") : classes[k]].push_back(k);
        }
        for (auto& [key, members] : groups) {
            Group& g = groups_[key];
            if (!g.tracker) g.tracker = TrackerOf<Tracker>::make(o_);
            // tracker input: the group's detections; one object found in two channels (head good / bad, car /
            // motorbike) keeps the higher score (the decoder's NMS is per channel). dets are not assumed sorted.
            std::vector<int> order;
            for (int i = 0; i < int(dets.size()); ++i) {
                const int c = dets[i].cls;
                if (c >= 0 && c < int(classes.size()) &&
                    std::find(members.begin(), members.end(), canon(classes, c)) != members.end())
                    order.push_back(i);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dets[a].score > dets[b].score; });
            std::vector<std::array<float, 5>> in;
            std::vector<int> in_ch;
            for (int i : order) {
                const Det& d = dets[i];
                bool dup = false;
                for (size_t q = 0; q < in.size() && !dup; ++q) {
                    if (in_ch[q] == d.cls) continue;  // same channel: already NMS-ed by the decoder
                    const float thr = classes[in_ch[q]] == classes[d.cls] ? same_name_iou : o_.track_merge_iou;
                    dup = bt::iou_xyxy({d.x1, d.y1, d.x2, d.y2}, {in[q][0], in[q][1], in[q][2], in[q][3]}) >= thr;
                }
                if (dup) continue;
                in.push_back({d.x1, d.y1, d.x2, d.y2, d.score});
                in_ch.push_back(d.cls);
            }
            auto live = g.tracker->update(in);
            std::unordered_set<int> alive;  // tracks the tracker still has (tracked or lost): their state is kept
            for (auto& t : live) {  // class evidence of every live track, also of the ones not output yet
                alive.insert(t.track_id);
                TrackState& st = g.state[t.track_id];
                st.missed = 0;
                if (t.det >= 0) st.votes[canon(classes, in_ch[size_t(t.det)])] += t.score;
            }
            // Tracks younger than min_hits frames are kept by the tracker but not output (junk-track filter).
            std::vector<typename Tracker::Output> tracks;
            for (auto& t : live) if (t.age + 1 >= o_.min_hits) tracks.push_back(t);
            const size_t n_live = tracks.size();
            for (auto& h : g.tracker->recently_lost(o_.track.track_buffer)) {
                auto it = g.state.find(h.track_id);
                if (it == g.state.end()) continue;
                alive.insert(h.track_id);  // may be found again: same class, display state
                TrackState& st = it->second;
                // Briefly-missed tracks stay at their predicted position (no flicker), but only ones that were output
                // live, and for at most as many frames as they were (a glitch seen once is not drawn 8 frames more).
                if (++st.missed > o_.hold_frames) st.filtered = false;  // gone for longer: smoothing starts over
                if (!st.shown || st.missed > std::min(o_.hold_frames, st.live)) continue;
                // a held box overlapping a live one is a stale copy of an object that already has a track
                bool covered = false;
                for (size_t i = 0; i < n_live && !covered; ++i) covered = bt::iou_xyxy(h.xyxy, tracks[i].xyxy) > 0.5f;
                if (!covered) tracks.push_back(h);
            }
            for (size_t ti = 0; ti < tracks.size(); ++ti) {
                const auto& t = tracks[ti];
                const bool held = ti >= n_live;
                TrackState& st = g.state[t.track_id];
                const std::array<float, 4> b = euro_step(st.filt, !st.filtered, t.xyxy, now_ms, o_);
                st.filtered = true;
                if (!st.shown && t.score >= conf) {  // first output: the reported class is fixed from here on
                    st.shown = true;
                    st.cls = best_class(st, members.front());
                }
                if (!st.shown) continue;
                TrackObj ob;
                ob.box = clamp_box(b, sw, sh);
                if (ob.box[2] - ob.box[0] < 1 || ob.box[3] - ob.box[1] < 1) continue;
                ob.raw = clamp_box(t.xyxy, sw, sh);
                ob.track = t.track_id;
                ob.cls = st.cls;
                ob.ch = held || t.det < 0 ? -1 : in_ch[size_t(t.det)];
                ob.score = t.score;
                ob.held = held;
                if (!held) ++st.live;
                out.push_back(ob);
            }
            for (auto e = g.state.begin(); e != g.state.end();) e = alive.count(e->first) ? std::next(e) : g.state.erase(e);
        }
        return out;
    }

    size_t n_tracks() const {  // tracked + lost (stat counters)
        size_t n = 0;
        for (auto& [k, g] : groups_) n += g.tracker ? g.tracker->n_tracks() : 0;
        return n;
    }
    size_t n_state() const {
        size_t n = 0;
        for (auto& [k, g] : groups_) n += g.state.size();
        return n;
    }

    // channels of one name with clearly the same box are one object (head good / bad)
    static constexpr float same_name_iou = 0.6f;

private:
    struct TrackState {
        BoxFilter filt;                  // output smoothing
        bool filtered = false;           // filt holds a sample
        bool shown = false;              // reached the camera conf once (display hysteresis); the class is fixed
        int cls = -1;
        int live = 0, missed = 0;        // frames output live / frames missed since the last detection
        std::map<int, float> votes;      // class -> summed detection score
    };
    struct Group {
        std::unique_ptr<Tracker> tracker;
        std::unordered_map<int, TrackState> state;  // track id -> output state
    };

    static int canon(const std::vector<std::string>& classes, int k) {
        return int(std::find(classes.begin(), classes.end(), classes[size_t(k)]) - classes.begin());
    }
    bool merged(const std::string& cls) const {
        return std::find(o_.track_merge.begin(), o_.track_merge.end(), cls) != o_.track_merge.end();
    }
    static int best_class(const TrackState& st, int fallback) {
        int best = fallback;
        float v = -1;
        for (auto& [c, s] : st.votes) if (s > v) { v = s; best = c; }
        return best;
    }
    static std::array<float, 4> clamp_box(std::array<float, 4> b, int sw, int sh) {
        for (int q : {0, 2}) b[q] = std::clamp(b[q], 0.f, float(sw));
        for (int q : {1, 3}) b[q] = std::clamp(b[q], 0.f, float(sh));
        return b;
    }

    const Options& o_;
    std::map<std::string, Group> groups_;  // "+" = the merged classes, else one per class name
};

}  // namespace aibox
