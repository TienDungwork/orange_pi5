// Vehicle attribute (brand / color / seat) policy of the engine: once per car track (header-only:
// engine/tests/attr_gate_test.cpp).
//
// The attribute model does not change its answer between two frames of one car, so each track is classified once,
// on its best view, instead of every vehicle_attr_interval_s (v0.8: 2 s, ~10 runs per passing car):
//  - while the track is shown, every real detection (not a held / predicted box) is offered. A box qualifies when its
//    short side >= min_px (96), conf >= min_conf (0.5), it keeps the edge margin (0.5 % of the frame: a car cut by the
//    border shows half a car) and long / short <= max_aspect (2.5: no slivers);
//  - the closest view, sent as soon as it is good enough: the best qualifying box so far (score = conf x area, as the
//    core's track shots) is kept as a small resized crop (the caller's make(), only when it beats the kept one) and
//    sent once it is a full view (short side >= good_px, 224: the crop - box +5 % each side - fills the 240 model
//    input, a larger car adds nothing), or once the car stopped getting closer (no gain of grow, 10 %, for settle_ms,
//    0.3 s: parked, turning away, leaving), at the latest max_wait_ms (1.5 s) after the first qualifying box. A fixed
//    window after the first qualifying box (v0.8.1: 0.5 s) classified approaching cars on a far ~100 px view while
//    the next frames held a 2-3x larger one, and sent after the plate event of most cars;
//  - one retry at most (max_tries 2): when that result's conf < retry_conf (0.6) and a later qualifying box is at
//    least retry_area (1.3x) the area of the sent one and retry_gap_ms (1 s) later, it is collected the same way;
//  - a track that ends (no detection for end_ms, 2 s) without ever qualifying sends its best box (edge penalty
//    applied) if that one's short side >= end_min_px (64): a small or cut-off car still gets a (weaker) answer;
//  - bounded: track records are pruned prune_ms (30 s) after they were last seen; crops held by all gates together
//    (`held`, shared by every camera) are capped at max_held (64, ~11 MB of 240x240 RGB), end-of-track fallback
//    crops at half of that, so fallbacks never crowd out qualifying views.
// The gate never looks at plates: every car track of a camera running vehicle_attr is classified, read or not.
#pragma once

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <utility>

namespace aibox {

struct AttrPolicy {
    float min_px = 96;           // short side of a qualifying box (decoded-frame px)
    float min_conf = 0.5f;       // detection conf of a qualifying box
    float edge = 0.005f;         // a qualifying box keeps this fraction of the frame from every border
    float max_aspect = 2.5f;     // long / short side of a qualifying box
    float edge_penalty = 0.5f;   // score factor of a box touching the border (fallback candidates)
    float good_px = 224;         // a qualifying box this large (short side) is sent at once
    float grow = 1.1f;           // a score gain this large = the car still gets closer ...
    double settle_ms = 300;      // ... none for this long: send the best box
    double max_wait_ms = 1500;   // send at the latest this long after the first qualifying box
    float retry_conf = 0.6f;     // a result below this may be retried ...
    float retry_area = 1.3f;     // ... on a box at least this much larger ...
    double retry_gap_ms = 1000;  // ... and this much later than the sent one
    int max_tries = 2;           // crops sent per track
    double end_ms = 2000;        // no detection this long = the track ended
    float end_min_px = 64;       // short side of an end-of-track fallback
    double prune_ms = 30000;     // forget a track this long after it was last seen
    int max_held = 64;           // crops held by all gates sharing the `held` counter (fallbacks: half)
};

struct AttrBox {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0, conf = 0;  // decoded-frame pixels, detection conf
    bool held = false;                                // predicted position, no detection this frame
};

// Result of one sent crop, written by the thread that ran the model: -1 = pending, else the attr's conf (min of
// brand / color / seat); 0 = the crop never ran (dropped from a full queue, model reloaded).
struct AttrResult {
    std::atomic<float> conf{-1.f};
};

inline float attr_area(const AttrBox& b) { return std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1); }
inline float attr_short(const AttrBox& b) { return std::min(b.x2 - b.x1, b.y2 - b.y1); }

inline bool attr_edge(const AttrPolicy& p, const AttrBox& b, int fw, int fh) {
    return b.x1 <= p.edge * fw || b.y1 <= p.edge * fh || b.x2 >= (1 - p.edge) * fw || b.y2 >= (1 - p.edge) * fh;
}

inline bool attr_qualifies(const AttrPolicy& p, const AttrBox& b, int fw, int fh) {
    const float w = b.x2 - b.x1, h = b.y2 - b.y1;
    if (b.held || !(w > 0) || !(h > 0)) return false;
    return std::min(w, h) >= p.min_px && b.conf >= p.min_conf && !attr_edge(p, b, fw, fh) &&
           std::max(w, h) <= p.max_aspect * std::min(w, h);
}

// conf x area, halved when the box touches the border (core/src/trackshots.cpp TrackShots::score)
inline float attr_score(const AttrPolicy& p, const AttrBox& b, int fw, int fh) {
    if (!(b.conf > 0)) return 0;
    float s = std::min(1.f, b.conf) * attr_area(b);
    if (attr_edge(p, b, fw, fh)) s *= p.edge_penalty;
    return s;
}

// Per-camera (post worker) state of one attribute model. Crop: a nullable handle to the copied crop
// (std::shared_ptr<...>). Keys: one per track ("<detector>/<class>/<track>").
template <class Crop>
class AttrGate {
public:
    struct Send {
        std::string key;
        Crop crop;
        std::shared_ptr<AttrResult> res;  // the model's thread stores the result here
        int try_n = 0;                    // 0 = the track's first crop, 1 = the retry
    };

    AttrGate(const AttrPolicy& p, std::atomic<int>* held) : p_(p), held_(held) {}
    ~AttrGate() {
        for (auto& kv : tracks_) release(kv.second);
    }
    AttrGate(const AttrGate&) = delete;
    AttrGate& operator=(const AttrGate&) = delete;

    // A real detection of track `key` at `now` (mono ms) in a fw x fh frame. make() -> Crop copies the crop of this
    // box; it is called only when the box becomes the track's candidate (null = nothing kept).
    template <class Make>
    void offer(const std::string& key, const AttrBox& b, int fw, int fh, double now, Make&& make) {
        auto ins = tracks_.try_emplace(key);
        Track& t = ins.first->second;
        if (ins.second) t.first = now;
        t.last = now;
        if (t.done) return;
        if (t.tries >= std::max(1, p_.max_tries)) { finish(t); return; }
        const bool q = attr_qualifies(p_, b, fw, fh);
        const float s = attr_score(p_, b, fw, fh), area = attr_area(b);
        if (t.tries > 0) {  // retry stage: only after a weak result, on a clearly larger box, a while later
            const float r = t.res ? t.res->conf.load() : 0.f;
            if (r < 0) return;  // the first crop's result is still pending
            if (r >= p_.retry_conf) { finish(t); return; }
            if (!q || area < p_.retry_area * t.sent_area || now - t.sent_t < p_.retry_gap_ms) return;
        } else if (!q) {  // first try, not qualifying: the end-of-track fallback (unless a view is being collected)
            if (t.q_t0 >= 0 || t.cand_q || b.held || attr_short(b) < p_.end_min_px || s <= t.cand_score) return;
            take(t, s, area, attr_short(b), now, false, p_.max_held / 2, make);
            return;
        }
        if (t.q_t0 < 0) {  // first qualifying box of this try
            t.q_t0 = now;
            t.gain_score = 0;
        }
        if (s >= p_.grow * t.gain_score) {  // the car still gets closer
            t.gain_score = s;
            t.gain_t = now;
        }
        if (t.cand && t.cand_q && s <= t.cand_score) return;
        take(t, s, area, attr_short(b), now, true, p_.max_held, make);  // a qualifying box always replaces a fallback
    }

    // Once per frame: views ready (full / settled / waited long enough) and tracks that ended -> out(Send&&); stale
    // records are pruned.
    template <class Out>
    void poll(double now, Out&& out) {
        for (auto it = tracks_.begin(); it != tracks_.end();) {
            Track& t = it->second;
            if (now - t.last > p_.prune_ms) {
                release(t);
                it = tracks_.erase(it);
                continue;
            }
            if (!t.done) {
                const bool ended = now - t.last >= p_.end_ms;
                const bool full = t.cand && t.cand_q && t.cand_short >= p_.good_px;
                if (t.q_t0 >= 0 && (ended || full || now - t.gain_t >= p_.settle_ms || now - t.q_t0 >= p_.max_wait_ms)) {
                    t.q_t0 = -1;  // no crop kept (cap / make failed): the next qualifying box starts again
                    if (t.cand && t.cand_q) send(it->first, t, out);
                }
                if (ended) {
                    if (t.cand && t.tries == 0) send(it->first, t, out);  // never qualified: best fallback
                    finish(t);
                }
            }
            ++it;
        }
    }

    size_t size() const { return tracks_.size(); }
    int held() const { return n_held_; }  // crops this gate holds

private:
    struct Track {
        double first = 0, last = 0;         // first / last real detection (mono ms)
        Crop cand;                          // the kept crop
        bool cand_q = false;                // ... of a qualifying box (else an end-of-track fallback)
        float cand_score = 0, cand_area = 0, cand_short = 0;
        double cand_t = 0;
        double q_t0 = -1;                   // first qualifying box of the current try (-1 = not collecting)
        float gain_score = 0;               // score of the last box that gained >= grow ...
        double gain_t = 0;                  // ... and its time
        int tries = 0;                      // crops sent
        float sent_area = 0;                // area / time of the last sent box (retry conditions)
        double sent_t = 0;
        std::shared_ptr<AttrResult> res;    // result of the last sent crop
        bool done = false;                  // nothing more to send for this track
    };

    template <class Make>
    void take(Track& t, float s, float area, float side, double now, bool q, int cap, Make& make) {
        const bool had = bool(t.cand);
        if (!had && held_ && held_->load() >= cap) return;
        Crop c = make();
        if (!c) return;
        if (!had) {
            ++n_held_;
            if (held_) ++*held_;
        }
        t.cand = std::move(c);
        t.cand_q = q;
        t.cand_score = s;
        t.cand_area = area;
        t.cand_short = side;
        t.cand_t = now;
    }

    void release(Track& t) {
        if (!t.cand) return;
        t.cand = Crop();
        --n_held_;
        if (held_) --*held_;
        t.cand_q = false;
        t.cand_score = 0;
    }

    void finish(Track& t) {
        release(t);
        t.q_t0 = -1;
        t.done = true;
    }

    template <class Out>
    void send(const std::string& key, Track& t, Out& out) {
        Send s;
        s.key = key;
        s.crop = std::move(t.cand);
        s.res = t.res = std::make_shared<AttrResult>();
        s.try_n = t.tries++;
        t.cand = Crop();
        --n_held_;
        if (held_) --*held_;
        t.sent_area = t.cand_area;
        t.sent_t = t.cand_t;
        t.cand_q = false;
        t.cand_score = 0;
        if (t.tries >= std::max(1, p_.max_tries)) t.done = true;
        out(std::move(s));
    }

    AttrPolicy p_;
    std::atomic<int>* held_;  // shared by every gate (null = no global cap)
    int n_held_ = 0;
    std::map<std::string, Track> tracks_;
};

}  // namespace aibox
