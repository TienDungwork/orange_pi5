// License-plate business logic of vehicle-deepstream (branch server_aioc, src/business/plate: rules, track,
// plate_recognizer), ported nearly verbatim (vd-notes/server_aioc_spec.md §2). Pure logic, no I/O; one
// PlateRecognizer per camera, driven by rules/vehicle_aioc.cpp. Times are seconds on one monotonic clock (the core
// uses the engine frame time).
//
// Deviations from the reference (plan_pi5_vehicle_parity.md §6, "quirks"):
//  - quirk 2: with send_mode 2 a track that entered the PLATE zone and got no reading at all is finalized with an
//    empty plate (emitted as "UNKOWN") instead of never producing an event (allow_empty_final);
//  - quirk 3: a track lost while inside the zone (no observation for > kMissTrackIdleS) is miss-finalized like one
//    that left the zone (finalizeMissed), instead of being deleted at 120 s without an event.
//  - decision (2026-11-25, PlateConfig early_agree / min_plate_chars; TrackPlateState keeps the reference when unset):
//    a plate is final as soon as one valid text was read early_agree times (3) - the event and the LiveView label
//    come while the vehicle is still in the zone, and the reads stop (NPU) - and reads shorter than min_plate_chars
//    (5: no plate style is shorter) do not vote, so a vehicle with only such reads is UNKOWN, not "4_unk". Replayed
//    on the GT clips (Xe 1, traffic_4min): same plates read, X_unk 64 -> 16, reads -7 / -32 %, final 2.2 -> 1.0 s /
//    8.7 -> 3.3 s after the zone entry (plan_pi5_vehicle_parity.md).
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aibox {
namespace aioc {

// detector class ids of the reference (labels_vehicle.txt); the core maps its class names to these
enum VehicleClass : int { kClassBus = 0, kClassCar = 1, kClassMotorbike = 2, kClassTruck = 3 };
int class_id(const std::string& cls);               // "bus" "car" "motorbike" "truck" -> id; -1 otherwise
const char* class_name(int cls);                    // id -> "bus" ...; "" for -1
const char* vehicle_type_code(int cls);             // id -> "BUS" "CAR" "MOTORBIKE" "TRUCK"; nullptr for -1

struct CharReading {
    std::string text;
    double confidence = 0.0;
};
using CharSequence = std::vector<CharReading>;
using PlateValidator = std::function<bool(const std::string&)>;

const std::set<std::string>& digitCarPrefixes();
const std::set<std::string>& alphaArmyPrefixes();
const std::vector<std::string>& defaultPlateStyles();

constexpr int kDefaultMaxRecognizeTimes = 5;  // reference code default; config.yaml (and the core rule) use 25
constexpr int kDefaultSendMode = 2;
constexpr const char* kEmptyPlate = "EMPTY";
constexpr const char* kUnknownPlate = "UNKOWN";  // the reference's spelling (VMS compatibility)
constexpr const char* kUnkSuffix = "_unk";
constexpr double kMissTrackIdleS = 1.0;
constexpr double kForceDeleteIdleS = 10.0;
constexpr double kForceDeleteAgeS = 120.0;
constexpr size_t kDedupCacheSize = 50;
constexpr double kDedupTtlS = 300.0;

bool matchesPlateStyle(std::string_view plate, std::string_view style);
bool isPlateValid(const std::string& plate, const std::vector<std::string>& styles);
bool isPlateValid(const std::string& plate);
std::string fuseChars(const std::vector<CharSequence>& readings);  // throws std::invalid_argument on mixed lengths
std::string selectBestPlate(const std::vector<CharSequence>& list_plate_chars, const PlateValidator& is_valid);
std::string normalizePlateForEmit(const std::string& plate, const std::vector<std::string>& styles);
std::string normalizePlateForEmit(const std::string& plate);
bool shouldEmitPlate(const std::string& plate, int send_mode = kDefaultSendMode);
int emitKind(const std::string& plate, bool has_violation);  // 0 UNKOWN/_unk, 1 valid, 2 violation

enum class PlateOcrStatus { kRejected = 0, kRecognized, kBestSnapshot, kFinalized, kFinalizedBestSnapshot };
inline bool plateOcrAccepted(PlateOcrStatus s) { return s != PlateOcrStatus::kRejected; }
inline bool plateOcrJustFinal(PlateOcrStatus s) {
    return s == PlateOcrStatus::kFinalized || s == PlateOcrStatus::kFinalizedBestSnapshot;
}
inline bool plateOcrBetterSnapshot(PlateOcrStatus s) {
    return s == PlateOcrStatus::kBestSnapshot || s == PlateOcrStatus::kFinalizedBestSnapshot;
}

// vehicle image: the nearest vehicle (larger box), then the higher mean char conf
struct SnapshotScore {
    double mean_conf = 0.0;
    double area = 0.0;
};
inline bool snapshotScoreBetter(const SnapshotScore& cand, const SnapshotScore& cur) {
    if (cand.area != cur.area) return cand.area > cur.area;
    return cand.mean_conf > cur.mean_conf;
}
// plate crop: the larger plate (5 % hysteresis), then the higher mean char conf
struct CropScore {
    double mean_conf = 0.0;
    double plate_area = 0.0;
    bool valid() const { return plate_area > 0.0; }
};
inline bool cropScoreBetter(const CropScore& cand, const CropScore& cur) {
    if (!cur.valid()) return cand.valid();
    if (!cand.valid()) return false;
    if (cand.plate_area > cur.plate_area * 1.05) return true;
    if (cand.plate_area * 1.05 < cur.plate_area) return false;
    return cand.mean_conf > cur.mean_conf;
}

class TrackPlateState {
public:
    TrackPlateState() = default;
    TrackPlateState(uint64_t track_id, double created_at_s, int max_recognize_times = kDefaultMaxRecognizeTimes,
                    std::vector<std::string> styles = defaultPlateStyles());
    // early_agree: final once one valid text was read that many times (0 = off, the reference); min_chars: shorter
    // reads do not vote (0 = all vote)
    void setDecision(int early_agree, int min_chars) {
        early_agree_ = early_agree;
        min_chars_ = min_chars;
    }
    // the plate the reads so far point to when it is a valid one ("" otherwise): the LiveView label before the decision
    std::string provisionalPlate() const;

    void onEnterPolygon(double now_s);
    void onLeavePolygon(double now_s);
    // allow_empty: finalize even without a reading (quirk 2; plate "" -> emitted as UNKOWN)
    bool tryFinalizeMiss(double now_s, bool allow_empty = false);
    bool canOcr() const;
    PlateOcrStatus addOcrReading(const CharSequence& chars, const std::string& raw, double now_s = 0.0,
                                 double mean_conf = 0.0, double sample_area = 0.0, double plate_area = 0.0);
    double idleOutOfZoneS(double now_s) const;
    double ageS(double now_s) const;
    bool shouldForceDelete(double now_s) const;

    bool pushed() const { return pushed_; }
    bool posted() const { return posted_; }
    void markPushed() { pushed_ = true; }
    void markPosted() {
        pushed_ = true;
        posted_ = true;
    }
    void unmarkPushed() { pushed_ = false; }
    double lastAttemptS() const { return last_attempt_s_; }
    void setLastAttemptS(double now_s) { last_attempt_s_ = now_s; }

    void addClass(int cls, double conf = 0.0);
    int votedCls() const;

    uint64_t trackId() const { return track_id_; }
    const std::string& plate() const { return plate_; }
    int plateRecognizeCount() const { return plate_recognize_count_; }
    bool hasFinalPlate() const { return has_final_plate_; }
    const std::string& emitPlate() const { return emit_plate_; }
    bool inPolygon() const { return in_polygon_; }
    bool everEnteredPolygon() const { return ever_entered_polygon_; }
    const CropScore& lastCropCandidate() const { return last_crop_cand_; }
    const std::string& bestSnapshotKey() const { return best_snapshot_key_; }
    double createdAtS() const { return created_at_s_; }
    double firstOcrAtS() const { return first_ocr_at_s_; }
    double finalAtS() const { return final_at_s_; }
    // core: last observation of the track (quirk 3: lost while in the zone)
    double lastSeenS() const { return last_seen_s_; }
    void setLastSeenS(double t) { last_seen_s_ = t; }

private:
    bool finalizePlate(double now_s, bool allow_empty = false, const std::string* agreed = nullptr);
    std::string decide() const;  // selectBestPlate over the reads that vote
    void pickBestSnapshotKey();

    uint64_t track_id_ = 0;
    int max_recognize_times_ = kDefaultMaxRecognizeTimes;
    int early_agree_ = 0;
    int min_chars_ = 0;
    std::vector<std::string> styles_ = defaultPlateStyles();
    double created_at_s_ = 0.0;
    double last_in_zone_at_s_ = 0.0;
    double first_ocr_at_s_ = 0.0;
    double final_at_s_ = 0.0;
    double last_seen_s_ = 0.0;
    bool in_polygon_ = false;
    bool ever_entered_polygon_ = false;
    int plate_recognize_count_ = 0;
    std::vector<CharSequence> list_plate_chars_;
    std::vector<std::string> list_plate_number_;
    std::string plate_;
    std::string emit_plate_;
    bool has_final_plate_ = false;
    std::vector<std::pair<int, double>> list_cls_;
    bool pushed_ = false;
    bool posted_ = false;
    double last_attempt_s_ = 0.0;
    std::map<std::string, SnapshotScore> samples_by_plate_;
    std::string best_snapshot_key_;
    CropScore last_crop_cand_;
};

// dedupe per (track, plate): two vehicles reading the same text ("UNKOWN") do not swallow each other
class DedupCache {
public:
    explicit DedupCache(size_t maxlen = kDedupCacheSize, double ttl_s = kDedupTtlS) : maxlen_(maxlen), ttl_s_(ttl_s) {}
    bool alreadyEmitted(uint64_t track_id, const std::string& plate, double now_s = 0.0) const;
    void remember(uint64_t track_id, const std::string& plate, double now_s = 0.0);
    bool tryEmit(uint64_t track_id, const std::string& plate, double now_s = 0.0);
    void forget(uint64_t track_id, const std::string& plate);
    size_t size() const { return seen_.size(); }

private:
    using Key = std::pair<uint64_t, std::string>;
    void evict(double now_s);
    size_t maxlen_;
    double ttl_s_;
    std::map<Key, double> seen_;  // key -> expiry (0 = none)
    std::deque<Key> fifo_;
};

struct PlateConfig {
    int send_mode = kDefaultSendMode;
    int max_recognize_times = 25;
    int early_agree = 3;      // final once a valid text was read 3 times (0 = the reference: 25 reads or zone exit)
    int min_plate_chars = 5;  // shorter reads do not vote (0 = all vote, the reference)
    std::vector<std::string> plate_style = defaultPlateStyles();
    // quirk 2 (UNKOWN for in-zone tracks without a reading) - only with send_mode 2
    bool unknown_without_read = true;
    // quirk 3 (finalize a track lost while in the zone)
    bool finalize_lost_in_zone = true;
};

struct ReadyEmit {
    uint64_t track_id = 0;
    std::string plate;         // normalized
    std::string snapshot_key;  // raw text of the best vehicle sample
    int vehicle_cls = -1;
    double created_at_s = 0.0, first_ocr_at_s = 0.0, final_at_s = 0.0;
    int recognize_count = 0;
};

class PlateRecognizer {
public:
    explicit PlateRecognizer(const PlateConfig& config);

    const PlateConfig& config() const { return config_; }
    bool observeVehicle(uint64_t track_id, int cls, double cls_conf, bool in_zone, double now_s);
    PlateOcrStatus addOcrReading(uint64_t track_id, const CharSequence& chars, const std::string& raw,
                                 double now_s = 0.0, double mean_conf = 0.0, double sample_area = 0.0,
                                 double plate_area = 0.0);
    CropScore lastCropCandidate(uint64_t track_id) const;
    size_t finalizeMissed(double now_s);
    std::string bestSnapshotKey(uint64_t track_id) const;
    bool awaitingSnapshot(uint64_t track_id) const;
    void collectReady(double now_s, std::vector<ReadyEmit>* out);
    bool commitEmit(uint64_t track_id, const std::string& plate, double now_s = 0.0);
    void settleEmit(uint64_t track_id, bool done);
    size_t cleanup(double now_s);
    size_t trackCount() const { return tracks_.size(); }
    bool hasTrack(uint64_t track_id) const { return tracks_.count(track_id) > 0; }
    bool plateEventPending(uint64_t track_id) const;
    const TrackPlateState* track(uint64_t track_id) const;
    // tracks whose plate is still read: in the zone, not final, under max_recognize_times
    bool canOcr(uint64_t track_id) const;
    size_t dedupSize() const { return dedup_.size() + done_.size(); }

private:
    bool readyLocked(TrackPlateState& state, double now_s);
    PlateConfig config_;
    std::map<uint64_t, TrackPlateState> tracks_;
    // tracks whose plate event was sent and whose state was dropped -> expiry: a vehicle still in the zone then (an
    // early decision, or 25 reads) must not start a second state (an UNKOWN event when it leaves)
    std::map<uint64_t, double> done_;
    DedupCache dedup_;
    double retry_interval_s_ = 1.0;
};

}  // namespace aioc
}  // namespace aibox
