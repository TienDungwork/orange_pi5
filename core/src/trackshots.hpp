// Nx best shots of every displayed track (cameras with nx_best_shot: an Nx camera while the box is in Nx mode).
// Nx cannot cut object images itself (the cameras are not recorded), so a track without an event (a vehicle whose
// plate was never read, a passer-by) would show "NO DATA" in Nx: per track LiveView displays, the core keeps the
// engine snapshot of its best moment (conf x box area, boxes cut by the frame edge penalised), crops the object from
// the best snap so far once the track has been displayed LIVE_MS (Nx closes its track soon after the object leaves),
// again from a clearly better snap when the track ends, (as the event best shots, events.cpp) and posts it to aiboxd
// (POST /api/v1/runtime/nx/track-shots), which publishes it to the plugin. Tracks whose best shot comes with an event
// (Core::emit) are skipped. Best effort: no spool, a failed post is dropped and counted.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.hpp"

namespace aibox {

class TrackShots {
public:
    using Send = std::function<void(const json& item)>;  // throws on failure
    using BoxAt = std::function<std::optional<BBox>(const std::string& cam, const std::vector<TrackKey>& keys, long long ts)>;
    using CropParams = std::function<std::pair<int, int>()>;  // (crop_max_side, JPEG quality)

    // snap policy: a new snap only for a score this much better, this long after the previous one, at most
    // MAX_SNAPS per track; at most MAX_HELD snaps held at once (every camera: full frames in the snap dir, RAM)
    static constexpr double IMPROVE = 1.3;
    static constexpr long long SNAP_GAP_MS = 300;
    static constexpr int MAX_SNAPS = 3;
    static constexpr size_t MAX_HELD = 32;
    static constexpr double EDGE = 0.005;          // box this close to the frame border: cut off
    static constexpr double EDGE_PENALTY = 0.5;
    static constexpr long long LIVE_MS = 500;      // displayed this long with a snap: that snap is sent (live shot)
    static constexpr long long GONE_MS = 2000;     // not displayed this long (frame time): the track ended
    static constexpr long long MAX_WAIT_MS = 30000;  // displayed this long (parked vehicle): sent without waiting
    static constexpr long long DONE_KEEP_MS = 60000; // a finished / event track is remembered (no second shot)
    static constexpr double STALE_S = 5.0;         // a camera without frames this long: its tracks end (sweep)
    static constexpr size_t MAX_TRACKS = 256;      // per camera
    static constexpr size_t QUEUE_MAX = 64;
    static constexpr long long BOX_FALLBACK_MS = 500;  // snap this close to the scored frame: its box is used

    struct Job {
        std::string cam, req;
        TrackKey key;
        BBox box;           // the scored frame's detection box
        long long ts = 0;   // the scored frame (epoch ms)
        double conf = 0.0;
    };

    TrackShots(IEngine* engine, Send send, BoxAt box_at, CropParams crop_params, Signal& stop_event,
               double snap_timeout = 2.0);
    ~TrackShots();

    void start();
    void join();

    // engine reader thread, every boxes message of a best-shot camera: the tracks LiveView displays in it (ts = frame
    // time, epoch ms; now = monotonic seconds)
    void observe(const std::string& cam, long long ts, const std::vector<const Obj*>& shown, double now);
    // an event of these tracks carries their best shot: none from here
    void covered(const std::string& cam, const std::vector<TrackKey>& keys, long long ts);
    // cameras without frames for STALE_S: their tracks end (status loop)
    void sweep(double now);
    // config applied: only these cameras keep state, the snaps of the others are released
    void retain(const std::set<std::string>& cams);

    static double score(const Obj& o);
    // tests: take the next finished track without the worker thread; build = snapshot -> crop -> post
    std::optional<Job> pop_job();
    bool build(const Job& job);
    size_t held() const;
    size_t tracks() const;
    json metrics() const;

private:
    struct Track {
        long long first = 0, last = 0;  // displayed (frame time)
        long long snap_ts = 0;          // frame of the held snap
        double best = 0.0;              // its score
        int snaps = 0;
        int seen = 0, held = 0;         // frames displayed / of those held (tracker prediction)
        std::string req;                // the held snap ("" = none)
        BBox box;
        double conf = 0.0;
        bool sent = false;              // a shot posted (live, or the final one)
        bool done = false;              // sent, or covered by an event
    };
    struct Cam {
        std::map<TrackKey, Track> tracks;
        double seen = 0.0;  // monotonic time of the last frame
    };

    void finish_locked(const std::string& cam, const TrackKey& key, Track& t);
    void send_locked(const std::string& cam, const TrackKey& key, Track& t);
    void release_locked(Track& t);
    bool make_room_locked(Cam& c);
    void count(const char* k, long long n = 1);
    void work_loop();

    IEngine* engine_;
    Send send_;
    BoxAt box_at_;
    CropParams crop_params_;
    Signal& stop_;
    double snap_timeout_;

    mutable std::mutex mu_;
    std::map<std::string, Cam> cams_;
    size_t held_ = 0;
    long long n_ = 0;
    std::map<std::string, long long> counts_;

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<Job> queue_;
    std::vector<std::thread> threads_;
};

}  // namespace aibox
