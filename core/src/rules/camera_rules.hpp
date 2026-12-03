// All enabled rules of one camera + LiveView display state + the track box history used to redraw an event's box at
// the snapped frame (port of CameraRules in runner/aibox_runner/rules/__init__.py).
#pragma once

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base.hpp"
#include "face.hpp"
#include "vehicle_attrs.hpp"

namespace aibox {

extern const std::vector<std::string> FACE_CLASSES;  // person (coco6 boxes) | head (head detector)
extern const std::map<std::string, std::string> IDENTITY_COLORS;
extern const char* STRANGER_LABEL;  // every face-class track not recognised (yet)
extern const char* PENDING_LABEL;   // = STRANGER_LABEL (compatibility names)
extern const char* NO_FACE_LABEL;
std::string class_label(const std::string& cls);  // LiveView class name in Vietnamese ("car" -> "Ô tô")

class CameraRules {
public:
    static constexpr long long HISTORY_MS = 15000;
    static constexpr double STRANGER_PAUSE_S = 1.0;
    static constexpr double LINE_BAND = 0.1;  // hidden(): a line-only function shows the objects this close (frame)

    CameraRules(std::string camera_id, std::vector<std::shared_ptr<Rule>> rules);

    std::string camera_id;
    std::vector<std::shared_ptr<Rule>> rules;
    std::vector<FaceVoting*> face_rules;
    long long last_ts = 0;
    // brand / colour / seats of the camera's vehicles (vehicle_attrs.hpp): filled from the vehicle_attr attrs, given to every
    // vehicle event (add_vehicle_attrs) and to the LiveView boxes (box_attrs)
    VehicleAttrStore vehicle_attrs;
    // a vehicle:attr model runs on this camera (Core::apply): a young car track without attributes is "pending"
    bool attrs_expected = false;

    std::vector<Event> on_boxes(const Boxes& msg);
    std::vector<Event> on_attr(const Attr& a);
    // box of any of `keys` at frame time ts (interpolated between processed frames, else nearest within max_gap_ms)
    std::optional<BBox> box_at(const std::vector<TrackKey>& keys, long long ts, long long max_gap_ms = 250) const;
    std::pair<std::vector<std::pair<Rule*, TrackKey>>, std::vector<std::string>> take_shots();
    std::set<TrackKey> violating() const;
    // per vehicle class the only tracks to crop for plates (nullopt in the map = every track); nullopt = no plate rule
    std::optional<std::map<std::string, std::optional<std::vector<int>>>> crop_only(const std::vector<Obj>& objs);
    std::vector<int> known_tracks(const std::string& cls = "person") const;
    const json* identity(const Obj& o) const;
    std::pair<std::string, std::optional<std::string>> display(const Obj& o) const;
    std::string label_for(const Obj& o) const;
    static std::string unrecognised_color(const Obj& o);
    bool face_colour_wins(const Obj& o) const;  // display() colour is not replaced by the violation red
    // LiveView: a box whose centre is outside every zone of the functions using its class - see .cpp
    bool hidden(const Obj& o) const;
    // LiveView box "rules": the functions concerning a box, [{rule_id, type[, zone | line][, dwell_s][, dir]}] - see .cpp
    json concerns(const Obj& o) const;
    json shapes() const;
    std::vector<std::string> texts() const;
    // LiveView "counters": per active counting function {rule_id, type, name, anchor {x, y}, values[, classes]} - see .cpp
    json counters() const;
    // the attributes of a vehicle given by any of its tracks: the store's links + the vehicles of the plate rules (one
    // vehicle = the tracks linked to one root); the best conf of them. nullptr = none known
    const VehicleAttrs* attrs_of(const std::vector<TrackKey>& keys) const;
    // LiveView box "attrs": {brand, color, seat} once known; {"pending": true} for a young car track of a camera
    // running a vehicle:attr model (the Nx plugin waits for the final vehicle type); null = nothing
    json box_attrs(const Obj& o) const;
    // an event of a vehicle (its track or ev.keys) gets the vehicle's attributes in ev.extra (VehicleAttrs::details)
    void add_vehicle_attrs(Event& ev) const;

    // carried over a config refresh (event bbox redraw, first-seen times)
    void adopt_history(CameraRules& old);
    std::map<TrackKey, long long> first_seen_copy() const {
        std::lock_guard<std::mutex> lk(hist_mu_);
        return first_seen_;
    }
    // memory accounting (soak test): frames in the history, boxes in them, first-seen entries
    std::array<size_t, 3> history_size() const {
        std::lock_guard<std::mutex> lk(hist_mu_);
        size_t boxes = 0;
        for (const auto& f : history_) boxes += f.second.size();
        return {history_.size(), boxes, first_seen_.size()};
    }

private:
    mutable std::mutex hist_mu_;  // appended by the engine reader, read by the event encoder
    std::deque<std::pair<long long, std::map<TrackKey, Obj>>> history_;
    std::map<TrackKey, long long> first_seen_;  // face tracks -> first frame ts (ms), only with face rules
};

}  // namespace aibox
