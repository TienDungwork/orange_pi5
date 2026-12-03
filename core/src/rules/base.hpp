// Rule base (port of runner/aibox_runner/rules/base.py): confidence hysteresis, polygon, schedule, cooldowns,
// per-track state GC, display hints, events.
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../counters.hpp"
#include "../geometry.hpp"
#include "../ordered.hpp"
#include "../protocol.hpp"
#include "registry.hpp"

namespace aibox {

extern const char* ZONE_COLOR;
extern const char* ALERT_COLOR;
extern const std::vector<std::string> VEHICLE_CLASSES;

struct Event {
    json rule_id;
    std::string rule_type, event_type, severity, title, camera_id;
    long long ts = 0;  // epoch ms (engine frame time)
    std::optional<int> track;
    std::optional<std::string> cls;
    double conf = 0.0;
    std::optional<BBox> bbox;
    json extra = json::object();
    std::optional<Polygon> polygon;        // drawn on the snapshot
    std::optional<Line> line;
    std::optional<std::string> label;      // bbox label on the snapshot
    bool notify = false;
    bool crop = false;                     // also attach a head/face crop of bbox (media label "face_crop")
    std::optional<std::string> shot;       // a snap requested earlier (best moment) instead of the newest frame
    std::vector<TrackKey> keys;
    std::optional<BBox> plate_box;         // plate box at plate_ts -> drawn + "plate_crop" media
    std::optional<long long> plate_ts;
    std::optional<int> image_max_w;        // store the overview image at most this wide
    // face rules: the engine's head crop (JPEG) of the face behind the decision, cut from the frame that face came
    // from (face_ts). The snapshot is the newest frame when the event is built, up to ~2 s later (1 s face window +
    // face_det / face_emb latency + held / gone tracks): the person may have moved or left by then, so this crop - not
    // the snapshot - is the event image in person_crop mode and the "face_crop" media in overview mode (events.cpp).
    std::optional<std::string> face_jpg;
    std::optional<long long> face_ts;
    // config.save_image of the rule: true = always store the image, false = never, nullopt = the global
    // events.save_image setting (EventPipeline::submit resolves it). Off: no snap, no JPEG; the event is still sent.
    std::optional<bool> save_image;
    // set by EventPipeline::submit when the image is off: "rule" (config.save_image = never) or "settings" (the rule
    // inherits and events.save_image is off) - written as details.image.off_by so the web can say where to turn it on
    std::string image_off_by;
    // Nx best shot (EventPipeline::submit): the image is off but the camera is an Nx camera in Nx mode, so the
    // object crop is still made and uploaded ephemeral (RAM only on the box, never stored) for the Nx plugin
    bool best_shot = false;
    // the plate crop JPEG to attach as the "plate_crop" media (aioc plates: the engine's warped plate), instead of a
    // crop of plate_box from the snapshot
    std::optional<std::string> plate_jpg;
    // the rule set the vehicle attribute fields itself (aioc): CameraRules::add_vehicle_attrs leaves the event alone
    bool own_attrs = false;
};

// idempotency key of an event (also referenced by attendance records)
std::string source_event_id(const Event& ev);

// rule config.save_image: "always" -> true, "never" -> false, anything else ("inherit", missing) -> nullopt
std::optional<bool> parse_save_image(const json& v);

// Employee embeddings as an N x D matrix of unit rows (float32, like numpy in the runner).
struct EmbMatrix {
    int dim = 0;
    std::vector<float> rows;          // N * dim
    std::vector<size_t> owners;       // employee index per row
    size_t size() const { return owners.size(); }
};

// Shared lookup data from /runtime/config (employees for faces, plates lists).
struct RuleContext {
    std::vector<json> employees;
    std::vector<json> plates;
    const EmbMatrix& employee_matrix();  // built lazily, thread-safe

private:
    std::once_flag once_;
    EmbMatrix matrix_;
};

std::optional<int> parse_hhmm(const json& s);

// List of {days:[0..6] (0 = Monday), start:"HH:MM", end:"HH:MM"}; empty = always on. end <= start = overnight.
class Schedule {
public:
    explicit Schedule(const json& raw = json());
    bool active(long long ts_ms) const;
    bool empty() const { return windows_.empty(); }

private:
    struct Window {
        std::set<int> days;
        int start, end;
    };
    std::vector<Window> windows_;
};

class Rule {
public:
    Rule(const json& rule, std::shared_ptr<RuleContext> ctx, const RuleTypeInfo& info);
    virtual ~Rule() = default;

    const RuleTypeInfo& info;
    std::string type;
    std::string title;
    double track_gc_s = 10.0;
    double hold_confirm_s = 2.0;  // a track that reached `confidence` stays a candidate while tracked

    json id;
    std::string camera_id;
    json cfg;
    std::shared_ptr<RuleContext> ctx;
    std::string name, event_type;
    double confidence, cooldown_s, track_cooldown_s;
    Schedule schedule;
    std::optional<Polygon> polygon;
    std::optional<Line> line;  // line rules (C2); drawn on event images
    std::string point_mode;    // "center" | "foot"
    std::set<std::string> classes;
    double fps;
    bool notify;
    // config.events = false: the function runs (its models, tracking, zones and LiveView boxes) but creates no events
    bool emit_events = true;
    std::string severity;
    std::optional<bool> save_image;  // config.save_image (nullopt = the events.save_image setting)

    std::set<TrackKey> violating;
    std::map<TrackKey, std::string> labels;
    std::vector<std::string> texts;
    OrderedDict<TrackKey, double> seen;  // dict order (predecessor / link searches: the first inserted wins ties)
    std::map<TrackKey, Obj> boxes;
    bool was_active = true;
    // best-moment snapshots wanted / no longer needed (plate rules, C2); CameraRules::take_shots drains them
    std::vector<TrackKey> shot_wanted;
    std::vector<std::string> shot_discard;
    // per-minute report counters (§8.2); the core replaces this private store with its shared, spooled one
    std::shared_ptr<CounterStore> counters = std::make_shared<CounterStore>();

    double cfg_float(const char* key, double def) const;
    int cfg_int(const char* key, int def) const;
    std::vector<std::string> required_caps() const { return requires_for(info, cfg); }
    virtual void set_context(std::shared_ptr<RuleContext> c) { ctx = std::move(c); }

    virtual bool active(long long ts_ms) const;
    std::vector<Event> process(long long ts_ms, const std::vector<Obj>& objs);
    std::vector<Event> attr(const Attr& a, long long ts_ms);

    virtual std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) = 0;
    virtual std::vector<Event> on_attr(const Attr&, long long, double) { return {}; }
    virtual void reset();
    virtual std::vector<Event> on_track_gone(const TrackKey&, long long) { return {}; }
    virtual std::vector<Obj> candidates(double now, const std::vector<Obj>& objs);
    virtual bool reads_plates() const { return false; }
    // tracks whose plate this rule still needs read (engine crop_only); nullopt = every track of its classes
    virtual std::optional<std::set<TrackKey>> plate_tracks(const std::vector<Obj>&) { return std::nullopt; }
    virtual void set_shot(const TrackKey&, const std::string&, long long, const json&, const std::optional<TrackKey>&) {}
    virtual json shapes() const;
    // live counter of the function for the LiveView "counters" (Nx counter objects): {"values": {...}} plus
    // "classes": {cls: {"in", "out"}} for line counts ("today" counts reset at local midnight, like the texts);
    // null = the function counts nothing
    virtual json counter() const { return nullptr; }
    // LiveView "rules" entry of a displayed box this function concerns (CameraRules::concerns): what the function
    // knows about the track at frame ts_ms, merged into the entry - "dwell_s" (zone dwell), "dir" (line crossing);
    // null = nothing
    virtual json box_facts(const TrackKey&, long long /*ts_ms*/) const { return nullptr; }
    // frame width / height of the boxes message (rules judging box shapes in pixels: person_down)
    virtual void set_frame_aspect(double) {}
    // decoded frame size of the boxes message in pixels (aioc vehicle logic: pixel thresholds)
    virtual void set_frame_size(int, int) {}
    // number of entries in the per-track / per-vehicle state (soak runs: must plateau as tracks come and go)
    virtual size_t state_size() const {
        return seen.size() + boxes.size() + labels.size() + violating.size() + track_last_.size() + confirmed_.size();
    }

    bool in_zone(const Obj& o) const;
    bool can_fire(const std::optional<TrackKey>& key, double now) const;
    bool track_fired(const TrackKey& key) const { return track_last_.count(key) > 0; }
    Event& urgent(Event& ev) const;  // critical events are always notified
    Event make_event(long long ts_ms, const Obj* obj, const json& extra = json::object(),
                     const std::optional<std::string>& title = std::nullopt,
                     const std::optional<std::string>& label = std::nullopt, bool mark = true);

    // A track lost moments ago (not in this frame, last box within max_gap_s) right where `o` appears: the tracker
    // lost the object and re-found it under a new id, or the detector changed its class.
    std::optional<TrackKey> predecessor(const Obj& o, double now, const std::set<TrackKey>& present,
                                        double max_gap_s = 1.5, double dist = 0.5, bool same_family = true) const;
    // The predecessor `prev` is very probably the same object as `o` (not another person stepping out where one was
    // lost in a crowd): lost <= same_gap_s ago, centre within same_dist x box size, box width / height within
    // same_size_ratio. Only then does a new track take over the "already reported" state (2026-11-20: on MOT20 GT a
    // different person appearing where another was lost inherited his intrusion event and never got one).
    static constexpr double same_gap_s = 1.0, same_dist = 0.25, same_size_ratio = 1.33;
    bool same_object(const TrackKey& prev, const Obj& o, double now) const;

protected:
    // subclass per-track state (Python per_track_state()): drop one track / clear all
    virtual void drop_track_state(const TrackKey&) {}
    virtual void clear_track_state() {}
    virtual std::vector<Event> gc(double now, long long ts_ms);

    // A new track continuing one lost moments ago takes over its entry time in `times` (popped from the old track);
    // its "already reported" state (track_last_) only when it is the same object (same_object; inherited_same_ tells
    // subclasses whether to carry their own reported flags too). Returns the predecessor.
    bool inherited_same_ = false;
    template <class Map>
    std::optional<TrackKey> inherit_track(const Obj& o, double now, const std::set<TrackKey>& present, Map& times,
                                          double max_gap_s = 1.5, bool same_family = true) {
        inherited_same_ = false;
        auto prev = predecessor(o, now, present, max_gap_s, 0.5, same_family);
        if (!prev || !times.contains(*prev)) return std::nullopt;
        auto v = times.pop(*prev);
        if (!v) return std::nullopt;
        times.set(o.key(), *v);
        inherited_same_ = same_object(*prev, o, now);
        auto it = track_last_.find(*prev);
        if (inherited_same_ && it != track_last_.end()) track_last_[o.key()] = it->second;
        return prev;
    }

    std::optional<double> rule_last_, notify_last_;
    std::map<TrackKey, double> track_last_;
    std::map<TrackKey, double> confirmed_;
};

}  // namespace aibox
