// Vehicle functions (port of runner/aibox_runner/rules/traffic.py): vehicle_access (xe ra/vào + biển số), speed
// (đo tốc độ), parking_occupancy (bãi đỗ / chỗ trống).
#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "counting.hpp"
#include "plates.hpp"

namespace aibox {

std::string hms(double s);  // 75 -> "01:15", 3725 -> "1:02:05"

class VehicleAccess : public PlateRecognition {
public:
    static constexpr double flash_s = 2.0;
    static constexpr int keep_days = 7;
    static constexpr double same_cross_s = 5.0;  // another track of the same vehicle crossing the same way: same pass
    static constexpr size_t max_inside = 10000;  // bound (C3): vehicles kept inside; the longest parked goes first
    VehicleAccess(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::string in_dir;
    double max_stay_s;
    LineCrosser crosser;
    OrderedDict<TrackKey, std::pair<std::string, long long>> passes;  // crossing waiting for its plate: (dir, ts_ms)
    OrderedDict<TrackKey, std::pair<std::string, double>> crossed;    // vehicle -> last crossing (dir, s)
    OrderedDict<TrackKey, double> flash;
    std::optional<OrderedDict<std::string, json>> inside;  // plate -> {since (ms), cls, alerted}; persisted next to the counters
    long long last_ts = 0;
    double last_stay_check = 0.0;

    bool active(long long ts_ms) const override;
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_track_gone(const TrackKey& key, long long ts_ms) override;
    json shapes() const override;
    json counter() const override;
    json box_facts(const TrackKey& k, long long) const override { return crosser.facts(k); }
    std::string state_path() const;  // "" without a counters spool
    size_t state_size() const override {  // inside: vehicles parked (forgotten after keep_days)
        return PlateRecognition::state_size() + passes.size() + crossed.size() + flash.size() + crosser.armed.size() +
               crosser.pending.size() + crosser.crossed_at.size() + (inside ? inside->size() : 0);
    }

protected:
    std::vector<Event> maybe_fire(const TrackKey& key, long long ts_ms, double now, bool gone = false) override;
    std::vector<Event> gc(double now, long long ts_ms) override;
    void drop_track_state(const TrackKey& k) override {
        PlateRecognition::drop_track_state(k);
        flash.erase(k);
    }
    void clear_track_state() override {
        PlateRecognition::clear_track_state();
        flash.clear();
    }
    void drop_vehicles(const std::set<TrackKey>* live) override;

private:
    void load();
    void save();
    std::vector<Event> overstays(long long ts_ms);
    std::vector<Event> access_event(const TrackKey& key, const Obj& o, const std::string& direction, long long ts_ms,
                                    const json* d);
    bool alerting_pass(const json& lst, const std::string& plate) const;
};

class SpeedZone : public Rule {
public:
    static constexpr double exit_grace_s = 0.5, lost_s = 1.0;
    static constexpr double live_traverse = 0.25, live_min_s = 0.3;  // live label: speed so far, see speed_label
    SpeedZone(const json& rule, std::shared_ptr<RuleContext> ctx);
    double distance_m, limit, min_traverse;
    bool read_plate;
    using Mark = std::pair<double, Point>;
    OrderedDict<TrackKey, double> first;
    OrderedDict<TrackKey, Mark> enter, last_in;
    OrderedDict<TrackKey, double> done;
    OrderedDict<TrackKey, PlateRead> plates;  // best plate read per track (read_plate)
    // event image: a snapshot while the vehicle is still in the zone (it has covered min_traverse of it, so it will be
    // measured), not the newest frame when it is measured (~0.6 s after it left: empty road / a sliver at the edge)
    OrderedDict<TrackKey, bool> shot_asked;
    OrderedDict<TrackKey, std::string> shots;
    std::optional<double> last_speed;
    long long count = 0, over = 0;

    bool active(long long ts_ms) const override;
    bool reads_plates() const override { return read_plate; }
    // tracks still to be measured (Python: every track, for ever) - the plate goes into the event at measuring time
    std::optional<std::set<TrackKey>> plate_tracks(const std::vector<Obj>& objs) override;
    size_t state_size() const override {
        return Rule::state_size() + first.size() + enter.size() + last_in.size() + done.size() + plates.size() +
               shot_asked.size() + shots.size();
    }
    std::optional<double> speed_of(const Mark& a, const Mark& b) const;
    std::optional<double> live_speed(const Mark& a, const Mark& b) const;
    static std::string speed_label(const std::string& cls, double kmh);
    std::optional<double> traverse(Point a, Point b) const;  // moved / the zone's extent along a -> b
    void set_shot(const TrackKey& key, const std::string& req, long long ts, const json& box,
                  const std::optional<TrackKey>& track) override;
    std::vector<Event> on_attr(const Attr& a, long long ts_ms, double now) override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_track_gone(const TrackKey& key, long long ts_ms) override;
    json counter() const override;

protected:
    void drop_track_state(const TrackKey& k) override;
    void clear_track_state() override;

private:
    std::optional<std::string> plate_of(const TrackKey& k) const;
    std::vector<Event> measure(const TrackKey& k, long long ts_ms, double now);
};

class ParkingOccupancy : public Rule {
public:
    static constexpr double exit_grace_s = 5.0, same_vehicle_iou = 0.6;
    ParkingOccupancy(const json& rule, std::shared_ptr<RuleContext> ctx);
    int capacity;
    double min_stay_s, sustain_s;
    bool alert_free;
    OrderedDict<TrackKey, double> enter, out_since, first;
    int parked = 0;
    bool full = false;
    std::optional<double> change_since;
    size_t state_size() const override { return Rule::state_size() + enter.size() + out_since.size() + first.size(); }
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    json counter() const override {
        return {{"values", {{"parked", parked}, {"capacity", capacity}, {"free", std::max(0, capacity - parked)}}}};
    }

protected:
    void drop_track_state(const TrackKey& k) override;
    void clear_track_state() override;
};

}  // namespace aibox
