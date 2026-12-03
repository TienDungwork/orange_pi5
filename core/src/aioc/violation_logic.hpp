// Direction (IN/OUT), wrong-way lane rule, rider counting / vote and the violation tracker + store of
// vehicle-deepstream server_aioc (src/business/direction, src/business/violation), ported nearly verbatim
// (vd-notes/server_aioc_spec.md §3, §4.1). Pure logic; rules/vehicle_aioc.cpp drives it per camera.
//
// Differences to the reference:
//  - the policy is the set of codes enabled on the camera (the core's rules no_helmet / overload_passenger /
//    wrong_way) plus a version; there is no MQTT state;
//  - the helmet sampling window ("near the camera") runs in the engine (engine/contract), which sends one "helmet"
//    attr per sample and a "helmet_window" attr when the window closes; the tracker keeps nearSample() for the
//    reference tests and gets the engine's samples through onSample() / onWindowClosed();
//  - the store is per camera (keyed by track only).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "../geometry.hpp"
#include "plate_logic.hpp"

namespace aibox {
namespace aioc {

struct Box {
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    double width() const { return x2 - x1; }
    double height() const { return y2 - y1; }
};

// ------------------------------------------------------------------ direction lines
struct DirectionLine {
    std::string name;  // "IN" | "OUT" | "REVERSE_DIRECTION" | ...
    Point p1, p2;
    bool has_direction = false;
    int positive_side = 1;  // sign of cross(p1, p2, .) on the arrow side
    bool normalized = true;
};

double cross(const Point& o, const Point& a, const Point& b);
DirectionLine makeDirectionLine(std::string name, const Point& p1, const Point& p2, const std::optional<Point>& arrow,
                                bool has_direction);
bool crossesLine(const DirectionLine& line, const Point& prev, const Point& curr);

constexpr const char* kIn = "IN";
constexpr const char* kOut = "OUT";
bool isInOut(const std::string& label);

class DirectionTracker {
public:
    static constexpr double kMinStep = 1e-4, kMaxStep = 0.20, kStaleS = 2.0, kIdleEraseS = 10.0;
    void setLines(std::vector<DirectionLine> lines);
    bool hasLines() const { return !raw_lines_.empty(); }
    void update(uint64_t track_id, const Point& anchor_px, double frame_w, double frame_h, double now_s);
    std::string directionOf(uint64_t track_id) const;
    void erase(uint64_t track_id) { tracks_.erase(track_id); }
    size_t cleanup(double now_s);
    size_t size() const { return tracks_.size(); }

private:
    struct Motion {
        double last_seen_s = 0.0;
        bool has_point = false;
        Point point;
        std::string crossed;
    };
    void scaleLines(double frame_w, double frame_h);
    std::vector<DirectionLine> raw_lines_, lines_;
    double frame_w_ = 0.0, frame_h_ = 0.0;
    std::unordered_map<uint64_t, Motion> tracks_;
};

// ------------------------------------------------------------------ wrong way (lane rules)
struct LaneRuleConfig {
    double entry_warmup_s = 0.75;
    double border_margin = 0.011;
    double max_gap_s = 1.0;
    int history_k = 8;
    int min_history = 4;
    int max_history = 30;
    double min_speed = 0.021;
    double wrong_way_min_angle_deg = 110.0;
    double wrong_way_min_s = 0.5;
    double min_displacement = 0.011;
    double min_displacement_bbox_ratio = 0.1;
    double cross_window_s = 3.0;
    double emit_hold_s = 2.0;
};

struct ReverseLine {
    DirectionLine line;  // pixels
    Point arrow;         // unit vector of the violating direction (pixels)
};
struct LaneGeometry {
    std::vector<ReverseLine> reverse;
    bool empty() const { return reverse.empty(); }
};
// reverse lines (normalized or pixel, with an arrow) -> pixel geometry; lines without an arrow are skipped
LaneGeometry buildLaneGeometry(const std::vector<DirectionLine>& reverse_lines, double frame_w, double frame_h);

struct TimedPoint {
    double t = 0.0;
    Point p;
};
bool medianVelocity(const std::deque<TimedPoint>& trajectory, size_t k, Point* velocity);

struct LaneState {
    struct Way {
        double streak_since = -1.0;
        double crossed_at = -1.0;
    };
    std::deque<TimedPoint> trajectory;
    bool has_anchor = false;
    Point anchor;
    double visible_since = -1.0;
    double last_t = -1.0;
    std::vector<Way> ways;
    bool wrong_way = false;
    bool pending = false;
};
void updateLane(const LaneRuleConfig& cfg, const LaneGeometry& geo, const Box& box, double frame_w, double frame_h,
                double t, LaneState* state);

// ------------------------------------------------------------------ riders
constexpr double kRiderBoxMargin = 0.02, kRiderMaxDx = 0.30, kRiderMinDy = -0.25, kRiderMaxDy = 0.75,
                 kRiderPreferDy = 0.20, kRiderWeightDx = 0.20, kRiderWeightDy = 0.10, kRiderWeightSource = 0.05,
                 kRiderWeightConf = 0.10, kRiderMotionNeutral = 0.50 * 0.5, kRiderMinScore = 0.42,
                 kRiderMinMargin = 0.08, kRiderDedupIou = 0.3, kRiderHeadMinConf = 0.5;
constexpr double kRiderSizeMin = 0.65, kRiderTopCutPx = 2.0, kRiderMaxHeadAspect = 1.25, kRiderSizeMax = 1.6,
                 kRiderChainDy = 1.6, kRiderChainDx = 1.5, kRiderOverlapSelf = 0.15, kRiderOverlapOther = 0.20;
constexpr int kRiderOverloadCount = 3;
constexpr int kRiderMaxLegal = kRiderOverloadCount - 1;
constexpr size_t kVoteSamples = 5;
constexpr size_t kVoteMinSamples = 3;

struct HeadDet {
    Box box;
    double conf = 0.0;
    bool no_helmet = false;
    bool certain = true;  // helmet / no_helmet; unk = false
    std::vector<size_t> sources;
    int cls = -1;
};
struct RiderCount {
    int people = 0;
    bool clean = true;
};

double riderScore(const HeadDet& head, const Box& vehicle, size_t vehicle_index);
void dedupHeads(std::vector<HeadDet>* heads);
void assignHeads(const std::vector<HeadDet>& heads, const std::vector<Box>& vehicles, std::vector<int>* owner);
bool vehicleOverlapped(const std::vector<Box>& vehicles, size_t index);
RiderCount countRiders(const std::vector<HeadDet>& heads, const std::vector<int>& owner, size_t vehicle,
                       bool overlapped, const Box& vehicle_box);

enum class RiderState { kWarmup, kNormal, kSuspect, kOverload };
class RiderVote {
public:
    void add(const RiderCount& count, bool no_helmet, double box_h);
    void finish();
    RiderState state() const;
    bool decided() const { return decided_; }
    bool overload() const { return overload_; }
    bool noHelmet() const { return no_helmet_; }
    bool suspect() const;
    int stableCount() const;
    size_t size() const { return size_; }
    std::string trace() const;

private:
    void decide();
    struct Obs {
        int count = 0;
        int vote = 0;
        bool no_helmet = false;
        double box_h = 0.0;
    };
    std::array<Obs, kVoteSamples> obs_{};
    size_t size_ = 0;
    bool decided_ = false, overload_ = false, no_helmet_ = false;
};

// ------------------------------------------------------------------ policy, tracker, store
constexpr const char* kNoHelmet = "NO_HELMET";
constexpr const char* kOverloadPassenger = "OVERLOAD_PASSENGER";
constexpr const char* kWrongWay = "WRONG_WAY";

// the codes enabled on the camera (by its rules); version bumps when they change
struct ViolationPolicy {
    std::set<std::string> codes;
    uint64_t version = 0;
    LaneRuleConfig lane;
    bool allows(const std::string& code) const { return codes.count(code) > 0; }
    void set(std::set<std::string> c) {
        if (c != codes) {
            codes = std::move(c);
            ++version;
        }
    }
};
struct TrackFacts {
    int vehicle_cls = -1;
    bool no_helmet = false, overload = false, wrong_way = false;
};
std::vector<std::string> evaluate(const ViolationPolicy& policy, const TrackFacts& facts);

constexpr int kMinVoteFrames = 3;
constexpr double kTrackIdleS = 10.0, kStoreRefreshS = 30.0, kHelmetSampleIntervalS = 0.1;
constexpr int kMaxHelmetRequests = 4 * static_cast<int>(kVoteSamples);
constexpr double kNearMinHeightRatio = 0.22, kNearKeepRatio = 0.85, kFrameEdgePx = 2.0, kNearSettleS = 0.3,
                 kNearShrinkS = 0.2, kNearSmoothAlpha = 0.4, kRiderHoldS = 4.0, kRiderGoneS = 1.0,
                 kNoHelmetMinConf = 0.85;

struct ViolationUpdate {
    uint64_t track_id = 0;
    std::vector<std::string> codes;
    bool refresh = false;
    int riders = 0;
    double hold_s = 0.0;
    int vehicle_cls = -1;
    bool want_shot = false;
};

class ViolationTracker {
public:
    explicit ViolationTracker(const ViolationPolicy* policy) : policy_(policy) {}

    void observe(uint64_t track_id, int cls, double conf, double now_s);
    // reverse lines (pixel geometry) or a frame size change: rebuild, reset lane states but the wrong_way flags
    void syncLanes(const std::vector<DirectionLine>& reverse_lines, uint64_t lines_version, double frame_w,
                   double frame_h);
    void observeLane(uint64_t track_id, const Box& box, double now_s);
    // the PLATE-zone flag of the reference's nearSample (sticky entered_zone)
    void markZone(uint64_t track_id, bool in_zone);
    // the reference's sampling window (kept for its tests; the engine runs the same window on the box)
    bool nearSample(uint64_t track_id, const Box& box, bool in_zone, double frame_w, double frame_h, double now_s);
    // a sample the engine took (helmet attr) / the window it closed (helmet_window attr)
    void onSample(uint64_t track_id, double now_s);
    void onWindowClosed(uint64_t track_id, double now_s);
    void observeHelmet(uint64_t track_id, bool no_helmet, const RiderCount& riders, double box_h);
    std::string riderTrace(uint64_t track_id) const;
    void collect(double now_s, std::vector<ViolationUpdate>* out, std::vector<uint64_t>* gone = nullptr);
    size_t size() const { return tracks_.size(); }
    int votedClass(uint64_t track_id) const;
    bool enteredZone(uint64_t track_id) const;

private:
    struct ClassVote {
        int cls = -1;
        int votes = 0;
        double conf_sum = 0.0;
    };
    struct Track {
        std::vector<ClassVote> votes;
        int frames = 0;
        int voted_cls = -1;
        bool facts_changed = true;
        uint64_t policy_version = UINT64_MAX;
        int helmet_requests = 0;
        int helmet_samples = 0;
        double smooth_h = 0.0, max_h = 0.0, shrink_since_s = 0.0, closed_at_s = 0.0;
        bool entered_zone = false;
        RiderVote riders;
        bool overload = false, no_helmet = false, want_shot = false;
        LaneState lane;
        double hold_s = 0.0, sampled_at_s = 0.0;
        std::vector<std::string> codes;
        double last_seen_s = 0.0, put_at_s = 0.0;
    };
    static int votedClassOf(const std::vector<ClassVote>& votes);
    static bool riderPending(const Track& track, double now_s);
    static void syncVote(Track* track);
    double holdOf(const Track& track, double now_s) const;

    const ViolationPolicy* policy_;
    LaneGeometry lane_geo_;
    uint64_t lines_version_ = UINT64_MAX;
    double frame_w_ = 0.0, frame_h_ = 0.0;
    std::unordered_map<uint64_t, Track> tracks_;
};

// The sent plate payload (the reference's PlateEmit without images), kept for late violations.
struct PlatePayload {
    uint64_t track_id = 0;
    std::string plate;       // normalized emit text ("" = no plate: parked path)
    int vehicle_cls = -1;
    std::string plate_color;
    std::string direction;
    std::optional<std::string> brand, color;
    std::optional<int> seats;
    int rider_count = 0;
    std::string plate_shot;  // snapshot request of the plate event (reused by late violations)
    std::string plate_jpg;   // plate crop JPEG
};

class ViolationStore {
public:
    static constexpr double kViolationTtlS = 180.0, kSentTtlS = 3600.0;
    explicit ViolationStore(double ttl_s = kViolationTtlS) : ttl_s_(ttl_s) {}
    void put(uint64_t track_id, std::vector<std::string> codes, double now_s, double hold_s = 0.0, int riders = 0,
             bool want_shot = false);
    std::vector<std::string> codesOf(uint64_t track_id) const;
    double holdOf(uint64_t track_id) const;
    bool holdReady(uint64_t track_id, double now_s) const;
    int ridersOf(uint64_t track_id) const;
    bool wantsShot(uint64_t track_id) const;
    bool needsEvidence(uint64_t track_id) const;
    std::vector<std::string> unsentCodes(uint64_t track_id) const;
    bool hasSentCode(uint64_t track_id) const;
    std::vector<std::string> claimPlate(const PlatePayload& plate, double now_s);
    bool claimLate(uint64_t track_id, const std::string& code, PlatePayload* plate);
    void onTrackGone(uint64_t track_id);
    size_t cleanup(double now_s);
    size_t size() const { return by_track_.size() + sent_.size(); }
    std::vector<uint64_t> tracks() const;  // tracks with an entry (codes / hold / want_shot)

private:
    struct Entry {
        std::vector<std::string> codes;
        double at_s = 0.0, hold_s = 0.0, hold_until_s = 0.0;
        int riders = 0;
        bool want_shot = false;
    };
    struct Sent {
        std::vector<std::string> codes;
        PlatePayload plate;
        bool has_plate = false;
        double at_s = 0.0;
    };
    const double ttl_s_;
    std::map<uint64_t, Entry> by_track_;
    std::map<uint64_t, Sent> sent_;
};

}  // namespace aioc
}  // namespace aibox
