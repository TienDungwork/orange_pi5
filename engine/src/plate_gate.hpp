// License-plate read policy of the engine (header-only: engine/tests/plate_gate_test.cpp).
//
// The core decides when a vehicle's plate is read (crop_only = vehicles inside the rule's zone, skip_crop = vehicles
// already decided); the engine only paces and prioritises the reads:
//  - per track, at most one vehicle crop to plate_det every plate_interval_s;
//  - safety net (the core never listing / never skipping a track, e.g. no plate rule zone, a parked car whose plate
//    is unreadable, an engine camera restart that forgot the lists): after max_tries crops or max_reads plate texts
//    of one track, its crops slow down to one every backoff_s (not a stop: a parked car turning shows its plate);
//  - plate crop queues are ordered by priority instead of FIFO: the first crop of a new vehicle, then repeats of
//    vehicles without a text yet, then vehicles already read. When the queue is full, the lowest priority (oldest
//    within it) is dropped, so under load the NPU reads every new vehicle once before re-reading old ones.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>

namespace aibox {

// One vehicle track's plate reads (shared by the post worker, which queues crops, and the crop thread, which counts
// the texts).
struct PlateTrack {
    std::atomic<int> tries{0};  // vehicle crops queued to plate_det
    std::atomic<int> reads{0};  // plate texts emitted (attr kind "plate")
    double last = 0;            // post worker: mono ms of the last crop (valid once tries > 0)
    double touched = 0;         // post worker: last frame the track asked for a crop (state pruning)
};

struct PlatePolicy {
    double interval_ms = 400;  // base interval per track
    int max_tries = 40;        // crops at the base interval (0 = no limit)
    int max_reads = 8;         // plate texts at the base interval (0 = no limit)
    double backoff_ms = 2000;  // interval once a limit is reached
};

// ms the track must wait after its last crop before the next one
inline double plate_wait_ms(const PlatePolicy& p, int tries, int reads) {
    const bool spent = (p.max_tries > 0 && tries >= p.max_tries) || (p.max_reads > 0 && reads >= p.max_reads);
    return spent ? std::max(p.interval_ms, p.backoff_ms) : p.interval_ms;
}

// A crop of `pt` may be queued at `now` (mono ms); then call plate_take().
inline bool plate_due(const PlatePolicy& p, const PlateTrack& pt, double now) {
    if (pt.tries.load() == 0) return true;  // first crop of the track: at once
    return now - pt.last >= plate_wait_ms(p, pt.tries.load(), pt.reads.load());
}

// Book a crop; returns its try index (0 = the track's first crop).
inline int plate_take(PlateTrack& pt, double now) {
    pt.last = now;
    return pt.tries.fetch_add(1);
}

// Queue priority of a plate crop (lower = more urgent): 0 = the first crop of a vehicle, 1 = a repeat of a vehicle
// without a plate text yet, 2 = a vehicle already read.
inline int plate_prio(int try_index, int reads) { return reads > 0 ? 2 : try_index > 0 ? 1 : 0; }

// Position to insert an item of priority `p` into a queue kept sorted by priority (FIFO within one priority):
// before the first queued item of a higher priority value. prio(i) = priority of the i-th queued item.
template <class PrioOf>
inline size_t prio_insert_pos(size_t n, int p, PrioOf prio) {
    for (size_t i = 0; i < n; ++i)
        if (prio(i) > p) return i;
    return n;
}

// Which queued item a full queue drops for an incoming item of priority `p`: the oldest of the highest priority
// value queued; n = the incoming item itself when it is less urgent than everything queued. prio(i) < 0 = never
// dropped (e.g. an embed request).
template <class PrioOf>
inline size_t prio_victim(size_t n, int p, PrioOf prio) {
    size_t v = n;
    int worst = -1;
    for (size_t i = 0; i < n; ++i) {
        const int q = prio(i);
        if (q > worst) { worst = q; v = i; }
    }
    if (v == n || p > worst) return n;
    return v;
}

}  // namespace aibox
