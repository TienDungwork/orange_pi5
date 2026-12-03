// The vehicle functions of vehicle-deepstream server_aioc on our rule framework (plan_pi5_vehicle_parity.md,
// vd-notes/contract_engine_core_parity.md). One VehicleModule per camera holds their per-camera state (plate
// recognizer, direction tracker, violation tracker + store, snapshot / crop banks) and is shared by the camera's
// rules of these types:
//   plate_recognition (config.logic "aioc", or env AIBOX_VEHICLE_LOGIC=aioc)  PLATE zone (polygon), plate events
//   direction_line     line + arrow, label IN | OUT: sets "direction" of the events, no events of its own
//   wrong_way          line + arrow (the forbidden direction): WRONG_WAY
//   no_helmet          NO_HELMET (engine "helmet" samples)
//   overload_passenger OVERLOAD_PASSENGER (same samples)
// Each frame / attr is processed once per camera by whichever of these rules is called first; the events go out
// through the rule they belong to (its id / type / emit_events). Violations are sent with the plate event of the
// track (one event per code, no plain plate event then), parked when no plate event comes, or late (a code decided
// after the plate event), as in the reference (§3.6).
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../aioc/plate_logic.hpp"
#include "../aioc/violation_logic.hpp"
#include "base.hpp"

namespace aibox {

// config.logic of a plate_recognition rule: "aioc" | "legacy"; else env AIBOX_VEHICLE_LOGIC ("aioc" = the new logic)
bool aioc_logic(const json& cfg);

class VehicleModule;

class AiocRule : public Rule {
public:
    AiocRule(const json& rule, std::shared_ptr<RuleContext> ctx, const RuleTypeInfo& info);
    ~AiocRule() override;

    std::vector<Obj> candidates(double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_attr(const Attr& a, long long ts_ms, double now) override;
    void set_shot(const TrackKey& key, const std::string& req, long long ts, const json& box,
                  const std::optional<TrackKey>& track) override;
    void set_frame_size(int w, int h) override;
    void reset() override;
    size_t state_size() const override;

    std::optional<aioc::DirectionLine> dline;  // direction_line / wrong_way: the line with its arrow (normalized)
    std::vector<Event> outbox;                 // events of this rule made while another rule processed the frame
    VehicleModule& module() { return *module_; }

protected:
    std::shared_ptr<VehicleModule> module_;
    std::vector<Obj> objs_;  // this frame's objects (unfiltered)
};

class AiocPlate : public AiocRule {
public:
    AiocPlate(const json& rule, std::shared_ptr<RuleContext> ctx);
    int send_mode = 2;
    int max_recognize_times = 25;
    int early_agree = 3;      // aioc::PlateConfig
    int min_plate_chars = 5;
    bool reads_plates() const override { return true; }
    std::optional<std::set<TrackKey>> plate_tracks(const std::vector<Obj>& objs) override;
};

class AiocDirectionLine : public AiocRule {
public:
    AiocDirectionLine(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::string label;  // IN | OUT
    json shapes() const override;
};

class AiocWrongWay : public AiocRule {
public:
    AiocWrongWay(const json& rule, std::shared_ptr<RuleContext> ctx);
    json shapes() const override;
};

class AiocHelmet : public AiocRule {  // no_helmet / overload_passenger
public:
    AiocHelmet(const json& rule, std::shared_ptr<RuleContext> ctx, const char* type);
};

// ------------------------------------------------------------------ the per-camera state
class VehicleModule {
public:
    static constexpr double vehicle_bottom_pad = 10.0;  // px
    static constexpr double anchor_bottom_ratio = 0.12;
    static constexpr double attr_conf_min = 0.85;     // vehicle_attr fields below it are missing
    static constexpr double attr_wait_s = 0.5;        // a final plate waits this long for the car's attributes
    static constexpr double plate_wait_s = 1.0;       // parked violations wait for a plate event (reference 1000 ms)
    static constexpr double plate_wait_zone_s = 15.0; // ... of a track that entered the PLATE zone
    static constexpr double bank_ttl_s = 120.0;
    // Event frames are snapped while the vehicle is in view and kept until its event is sent (the reference's
    // snapshot bank): the best (vehicle area, mean char conf) frame per read text, a "presence" frame of a vehicle in
    // the zone that has no read yet (UNKOWN events), the helmet evidence sample, the frame where a code was decided.
    static constexpr int max_vehicle_shots = 12;      // read-text snapshots requested per track
    static constexpr double vehicle_shot_gap_s = 0.25;
    static constexpr size_t max_kept_texts = 4;       // read texts whose best frame is kept per track
    static constexpr double presence_after_s = 0.4;   // in the zone this long without a read: snap it
    static constexpr double presence_grow = 1.25;     // ... again when its box got this much larger
    static constexpr int max_presence_shots = 3;
    static constexpr double presence_gap_s = 0.3;

    explicit VehicleModule(std::string camera_id);
    // the module of a camera, created on first use; the rules keep it alive
    static std::shared_ptr<VehicleModule> attach(const std::string& camera_id, AiocRule* rule);
    void detach(AiocRule* rule);

    void frame(AiocRule* caller, long long ts_ms, const std::vector<Obj>& objs);
    void attr(AiocRule* caller, const Attr& a, long long ts_ms);
    void set_shot(AiocRule* rule, const TrackKey& key, const std::string& req, long long ts);
    void set_frame_size(int w, int h);
    std::optional<std::set<TrackKey>> plate_tracks(const std::vector<Obj>& objs) const;
    void reset();
    size_t state_size() const;

    // inspection (tests)
    const aioc::PlateRecognizer* plates() const { return plates_.get(); }
    const aioc::ViolationTracker& violations() const { return tracker_; }
    const aioc::ViolationStore& store() const { return store_; }
    std::string direction_of(int track) const { return direction_.directionOf(static_cast<uint64_t>(track)); }

private:
    struct Shot {
        std::string req;
        long long ts = 0;
        bool used = false;
    };
    struct Crop {
        std::string jpg;
        aioc::CropScore score;
        std::string plate_color;
    };
    struct AttrRec {
        std::optional<std::string> brand, color;
        std::optional<int> seats;
        bool any = false;
    };
    struct Evidence {
        Shot shot;
        bool over = false;
        double box_h = 0.0;
        double at = 0.0;
    };
    struct TrackBank {
        Obj last;              // last box (normalized)
        double last_seen = 0.0;
        std::map<std::string, Crop> crops;  // raw text -> best plate crop
        struct TextShot {
            Shot shot;
            aioc::SnapshotScore score;
        };
        std::map<std::string, TextShot> text_shots;  // read text -> its best frame (vehicle area, conf)
        double last_vehicle_req = -1e18;
        int vehicle_reqs = 0;
        std::optional<Shot> presence;  // a frame of the vehicle in the zone before any read
        double presence_area = 0.0;
        double last_presence_req = -1e18;
        int presence_reqs = 0;
        double zone_since = -1.0;      // first frame in the PLATE zone
        std::optional<Shot> code_shot; // the frame where a violation code was decided (WRONG_WAY: just crossed)
        std::optional<Evidence> evidence;
        AttrRec attrs;
        std::string labelled;  // plate label set on the LiveView
        bool final_label = false;  // the label of the decision is set (no more updates)
    };
    enum class Want { Vehicle, Evidence, Presence, Code };
    struct PendingShot {
        int track;
        Want what;
        std::string key;  // raw text (Vehicle)
        bool over = false;
        double box_h = 0.0;
        aioc::SnapshotScore score;  // Vehicle: the read's (mean conf, vehicle area)
    };
    struct Parked {
        double first_s = 0.0;
        bool shot_requested = false;
    };
    struct PendingEmit {
        aioc::ReadyEmit r;
        double due = 0.0;
    };

    void sync_members();
    void process_frame(AiocRule* caller, long long ts_ms, const std::vector<Obj>& objs);
    void on_plate(const Attr& a, double now);
    void on_helmet(const Attr& a, double now);
    void on_vehicle_attr(const Attr& a);
    void after(long long ts_ms, double now);
    void emit_ready(long long ts_ms, double now);
    void emit_parked(long long ts_ms, double now);
    void cleanup(double now);
    void want_shot(int track, Want what, const std::string& key = {}, bool over = false, double box_h = 0.0,
                   aioc::SnapshotScore score = {});
    void discard(Shot& s);
    // the event frame of a track: code "" = plate event (the snapshot key's frame, else the best read frame, else
    // the presence frame); helmet codes: the evidence sample first; other codes: the frame of the decision first
    std::optional<std::string> pick_shot(int track, const std::string& code, const std::string& snapshot_key);
    bool has_frame(const TrackBank& b) const;
    aioc::Box px_box(const Obj& o) const;
    aioc::Box px_box_json(const json& b) const;
    int voted_class(uint64_t id) const;
    aioc::PlatePayload payload_for(uint64_t id, const std::string& plate, int cls, const std::string& snapshot_key);
    void send(AiocRule* owner, long long ts_ms, uint64_t id, const aioc::PlatePayload& p, const std::string& code,
              std::optional<std::string> shot);
    AiocRule* owner_of(const std::string& code) const;
    void drain_discards(AiocRule* caller);
    void refresh_labels();

    std::string camera_id_;
    std::vector<AiocRule*> members_;
    std::set<AiocRule*> attr_round_;
    AiocRule* cur_caller_ = nullptr;  // the rule processing the current message (gets the shot wants)
    bool members_dirty_ = true;
    long long last_frame_ts_ = -1;
    int frame_w_ = 1920, frame_h_ = 1080;

    AiocPlate* plate_rule_ = nullptr;
    std::vector<Polygon> plate_zones_;
    std::unique_ptr<aioc::PlateRecognizer> plates_;
    aioc::PlateConfig plate_cfg_;
    aioc::DirectionTracker direction_;
    aioc::ViolationPolicy policy_;
    aioc::ViolationTracker tracker_{&policy_};
    aioc::ViolationStore store_;
    std::vector<aioc::DirectionLine> reverse_lines_;
    uint64_t lines_version_ = 0;
    bool attrs_seen_ = false;

    std::map<int, TrackBank> banks_;
    std::vector<PendingShot> pending_shots_;
    std::vector<std::string> discards_;
    std::map<int, Parked> parked_;
    std::map<uint64_t, PendingEmit> pending_emit_;
    double last_cleanup_ = 0.0;
};

}  // namespace aibox
