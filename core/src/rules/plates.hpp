// plate_recognition (port of the plate half of runner/aibox_runner/rules/recognition.py; decision policy C,
// 2026-10-26, with the read vote of 2026-11-20): a vehicle = the tracks linked to one root track (class flips car <->
// truck, ID switches). Every plate read (engine plate_det -> plate_ocr attrs) adds its score conf x log1p(area) to its
// text; the vehicle's plate is the text with the highest total, Vietnamese layouts first (policy C took the single best
// read: on the rule-logic audit 6 reads of the right plate at .60 lost to 3 identical wrong reads at .65). A clearly
// good read still decides at once; otherwise the vote decides when the vehicle leaves the zone / is lost (lost_s) / is
// gone (track GC). Per-plate dedupe; best-moment snapshots (the best read of the winning text).
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base.hpp"

namespace aibox {

std::string normalize_plate(const std::optional<std::string>& text);  // upper, Đ -> D, only [0-9A-Z]
std::string format_plate(const std::string& plate);                   // 30A12345 -> 30A-123.45 (display only)
bool plate_is_good(const std::string& text);                          // a Vietnamese plate layout
double iou(const Obj& a, const Obj& b);

// One OCR read of a plate. Of two reads the better one is a Vietnamese layout over any other text, then the higher
// conf x log1p(area): the sharpest read of the biggest (nearest) plate; log1p because twice the pixels is not twice as
// legible.
struct PlateRead {
    std::string text;  // normalize_plate()d
    double conf = 0.0;
    double area = 0.0;  // plate box in px (0: not sent)
    bool good = false;  // plate_is_good(text)

    double score() const;
    // a "plate" attr with a plausible text (5..10 chars) and a finite conf / area; nullopt otherwise
    static std::optional<PlateRead> from(const Attr& a);
};
bool better(const PlateRead& a, const PlateRead& b);  // a is the better read of the two

class PlateRecognition : public Rule {
public:
    static constexpr int exit_frames = 2;        // frames outside the zone (after inside) before deciding
    static constexpr double lost_s = 1.0;        // vehicle not seen this long: decide (not at track GC)
    static constexpr double link_s = 0.6;        // a track starting this soon where an undecided one was lost
    static constexpr double link_iou = 0.6;      // two tracks overlapping this much in one frame are one vehicle
    static constexpr double min_dedupe_s = 10.0; // same plate on this camera: one event within max(cooldown_s, this)
    static constexpr int image_max_w = 1280;
    static constexpr int max_shots = 4;
    static constexpr long long shot_gap_ms = 300;
    // bound (C3; Python: unbounded): plates remembered for the per-plate dedupe (the oldest goes first)
    static constexpr size_t max_plate_last = 4096;

    PlateRecognition(const json& rule, std::shared_ptr<RuleContext> ctx);
    PlateRecognition(const json& rule, std::shared_ptr<RuleContext> ctx, const RuleTypeInfo& info);

    std::string alert_on;
    double min_text_conf, dedupe_s;
    // optional rule config, defaults from the Xe 1 replay. Before it leaves the zone an undecided vehicle is decided
    // by a Vietnamese layout read with conf >= early_conf (> 1: never) of a plate >= early_area px, or on its best
    // read so far once it has been in the zone for decide_after_s (0: off); "<key>_motorbike" sets them for
    // motorbikes. A decided plate is "certain" when its read is a Vietnamese layout with conf >= certain_conf.
    struct DecideEarly {
        double early_area, decide_after_s;
    };
    double early_conf, certain_conf;
    DecideEarly car_early, motorbike_early;
    const DecideEarly& early_for(const std::string& cls) const { return cls == "motorbike" ? motorbike_early : car_early; }
    // Xe 1 replay: conf 0.71..0.73 x area 1200..1500 px is one plateau for cars (+-2 vehicles); a smaller area or a
    // time limit misreads far cars (35 -> 31 of 36 right), a higher conf waits for nearly every vehicle to leave.
    // Motorbikes read the same (20/36) at any area or time limit, so they decide early and their plate shows while
    // they are in view: 0.15 s instead of 0.55 s from the first read (median). certain_conf 0.7 flags half the wrong
    // plates and 3 of 54 right ones.
    static constexpr double default_early_conf = 0.72, default_certain_conf = 0.7;
    static constexpr DecideEarly default_car_early{1500, 0}, default_motorbike_early{600, 0.5};
    bool takes_shots = true;  // snapshot at the best plate read (the event image), not at the (later) event

    // per vehicle (keyed by its root track)
    // the vote (2026-11-20): every read adds its score (conf x log1p(area)) to its text; the vehicle's plate is the
    // text with the highest total (Vietnamese layouts first). One sharper but wrong read no longer beats a plate read
    // right many times (6 x 30A12345 @ .60 lost to 3 x 30A12346 @ .65). A clearly good read still decides at once.
    struct Tally {
        double score = 0.0;
        int n = 0;
        PlateRead best;  // the best single read of this text (the event image follows it)
    };
    OrderedDict<TrackKey, std::map<std::string, Tally>> tally;
    PlateRead vote_winner(const TrackKey& key) const;  // tally must hold the vehicle
    // the vehicle's plate so far: the vote winner's best read (or the early-deciding read)
    OrderedDict<TrackKey, PlateRead> best_read;
    OrderedDict<TrackKey, int> reads;  // reads taken (the event's "reads")
    OrderedDict<TrackKey, json> decided;
    OrderedDict<TrackKey, bool> was_in_zone;
    OrderedDict<TrackKey, double> zone_since;  // when the vehicle was first seen in the zone
    // decided by a read whose shot is only requested once on_attr returns: fired with the next frame
    std::vector<TrackKey> fire_next;
    OrderedDict<TrackKey, int> out_frames;
    OrderedDict<TrackKey, bool> fired;  // vehicle reported (or deduped as reported): never another event
    OrderedDict<TrackKey, std::set<TrackKey>> members;
    struct ShotPlate {
        long long ts;
        json box;
        TrackKey track;
    };
    OrderedDict<TrackKey, long long> shot_ts;  // ts of the read behind the last shot requested
    OrderedDict<TrackKey, int> shot_n;
    OrderedDict<TrackKey, ShotPlate> shot_plate;
    OrderedDict<TrackKey, std::string> shots;  // vehicle -> snap req (the core sends the snap)
    // per track
    OrderedDict<TrackKey, TrackKey> alias;  // track -> the vehicle (root track) it belongs to
    OrderedDict<TrackKey, double> first;
    OrderedDict<std::string, double> plate_last;
    OrderedDict<TrackKey, double> present_t;  // last frame with a box of the track (any score): label eviction (C3)
    std::map<std::string, json> lists;

    size_t state_size() const override {
        size_t n = Rule::state_size() + best_read.size() + tally.size() + reads.size() + decided.size() +
                   was_in_zone.size() + zone_since.size() + out_frames.size() + fired.size() + fire_next.size() +
                   shot_ts.size() + shot_n.size() + shot_plate.size() + shots.size() + alias.size() + first.size() +
                   plate_last.size() + present_t.size();
        for (const auto& [r, ms] : members) n += 1 + ms.size();
        return n;
    }
    void set_context(std::shared_ptr<RuleContext> c) override;
    void reset() override;
    void set_shot(const TrackKey& key, const std::string& req, long long ts, const json& box,
                  const std::optional<TrackKey>& track) override;
    bool reads_plates() const override { return true; }
    std::optional<std::set<TrackKey>> plate_tracks(const std::vector<Obj>& objs) override;
    TrackKey root(TrackKey key) const;
    std::set<TrackKey> members_of(const TrackKey& root) const;

    std::vector<Event> on_attr(const Attr& a, long long ts_ms, double now) override;
    std::vector<Obj> candidates(double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_track_gone(const TrackKey& key, long long ts_ms) override;

protected:
    void link(TrackKey a, TrackKey b);
    void link_tracks(double now, const std::vector<Obj>& objs);
    std::optional<Obj> latest_box(const TrackKey& root) const;
    std::optional<TrackKey> key_for(const Attr& a) const;
    bool want_shot(const TrackKey& key, long long ts_ms);  // true: a shot is requested
    bool decides_early(const PlateRead& r, const std::string& cls) const;
    bool pending(const TrackKey& key) const;  // read at least once, not decided yet
    void decide(const TrackKey& key);         // the vehicle's plate = its best read
    void label_vehicle(const TrackKey& root);  // labels[] of every track: the decided plate / the best read + " ?"
    bool alerting(const json& d) const;
    virtual std::vector<Event> maybe_fire(const TrackKey& key, long long ts_ms, double now, bool gone = false);
    std::vector<Event> decide_lost(long long ts_ms, double now);
    void touch_plate(const std::string& plate, double now);  // plate_last[plate] = now, moved to the end
    double last_seen_of(const TrackKey& root) const;  // max seen over the vehicle's tracks
    std::vector<TrackKey> keys_by_recency(const TrackKey& root) const;

    std::vector<Event> gc(double now, long long ts_ms) override;
    // per_track_state: first, alias (vehicle state is dropped in gc once every track of the vehicle is gone)
    void drop_track_state(const TrackKey& k) override {
        first.erase(k);
        alias.erase(k);
    }
    void clear_track_state() override {
        first.clear();
        alias.clear();
    }
    // VEHICLE_STATE: drop the entries of vehicles not in `live` (live = nullptr: all)
    virtual void drop_vehicles(const std::set<TrackKey>* live);
};

}  // namespace aibox
