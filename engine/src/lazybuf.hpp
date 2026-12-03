// Lazily allocated buffer slots (detector output / staging buffers, frame-pool trim), header-only so the bounding
// logic is unit-tested without the NPU: engine/tests/lazybuf_test.cpp.
//
// pi6 2026-10-23: every detector allocated (and zero-filled, so resident) 32 output buffers of its largest graph
// (~2.5-2.8 MB at B8, 640x384) and 3 B8 staging buffers at load time: 4 detectors = ~330 MB + ~70 MB of anonymous
// memory with no camera running, although at most a few output buffers are ever in use at once (stat outbufs_busy
// 0-1 at 8..16 cameras) and a detector no camera uses never needs any. Buffers now get their bytes on first use and
// keep them (high-water mark), so memory follows what is actually in flight.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace aibox {

// Claims the first free slot (refs 0 -> refs) of `bufs` and makes sure it holds at least `bytes`, growing it on the
// claiming thread (the slot is its own until refs drop to 0 again, so the resize races nobody; other slots' data is
// never looked at). Slots are scanned in order, so a slot is first claimed only while every slot before it is busy:
// the slots with bytes are always a prefix, and their number is the most ever in use at once. `allocated` (if given)
// is increased by the bytes added. null when every slot is busy. B: {std::vector<T> data; std::atomic<int> refs;}
template <class B>
B* claim_lazy(std::vector<std::unique_ptr<B>>& bufs, int refs, size_t bytes, std::atomic<size_t>* allocated = nullptr) {
    B* got = nullptr;
    for (auto& b : bufs) {
        int zero = 0;
        if (b->refs.compare_exchange_strong(zero, refs)) { got = b.get(); break; }
    }
    if (!got) return nullptr;
    const size_t elems = (bytes + sizeof(got->data[0]) - 1) / sizeof(got->data[0]);
    if (got->data.size() < elems) {
        const size_t before = got->data.size() * sizeof(got->data[0]);
        got->data.resize(elems);
        if (allocated) *allocated += got->data.size() * sizeof(got->data[0]) - before;
    }
    return got;
}

// Grows `buf` to `bytes` on first use (staging buffers: the gather thread owns the slot while it fills it).
template <class T>
void ensure_bytes(std::vector<T>& buf, size_t bytes, std::atomic<size_t>* allocated = nullptr) {
    const size_t elems = (bytes + sizeof(T) - 1) / sizeof(T);
    if (buf.size() >= elems) return;
    const size_t before = buf.size() * sizeof(T);
    buf.resize(elems);
    if (allocated) *allocated += buf.size() * sizeof(T) - before;
}

// Frame pool trim (camera.cpp): how many idle frames to release at the end of a trim window. Keeps what the busiest
// of the current and the previous window had in use plus `spare`, never less than `min_keep`, and only frees idle
// ones. Releasing all of them at once (was: one per minute) brings a camera back from a burst high-water mark
// (queue_depth + 6 frames of ~6.8 MB at 1080p) within two windows instead of 5+ minutes.
inline size_t pool_trim_count(size_t all, size_t free, size_t peak, size_t peak_prev, size_t spare = 1,
                              size_t min_keep = 2) {
    const size_t keep = std::max(std::max(peak, peak_prev) + spare, min_keep);
    if (all <= keep) return 0;
    return std::min(all - keep, free);
}

// Frame-pool cap of a camera: queue_depth + 6 frames (FIFO + the one being written + latest + frames in flight in
// gather / NPU / post), bounded by `budget_mb` of frame bytes (snapshot + letterbox inputs) but never below
// queue_depth + 3 (FIFO, writing, one in flight). budget_mb <= 0: no byte bound. A 1080p frame with one 640x384
// letterbox is ~6.8 MB: 8 frames = 54 MB per camera, 870 MB at 16 cameras, all of it held after a burst.
inline size_t pool_max_frames(int queue_depth, size_t frame_bytes, double budget_mb) {
    const size_t depth = size_t(std::max(1, queue_depth));
    const size_t hi = depth + 6, lo = depth + 3;
    if (budget_mb <= 0 || frame_bytes == 0) return hi;
    const size_t by_bytes = size_t(budget_mb * 1024.0 * 1024.0 / double(frame_bytes));
    return std::clamp(by_bytes, lo, hi);
}

}  // namespace aibox
