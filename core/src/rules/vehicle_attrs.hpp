// Vehicle attributes of one camera: brand / colour / seats of a car (engine attr kind "vehicle_attr", model
// car_attribute_v1 ported from the pi5 ALPR; about once per car track, maybe a second, better try). Kept per vehicle -
// the tracks linked to one root track (ID switches: a new track where a vehicle was lost moments ago, like the plate
// rule's links) - with the best conf, and given to every event of a vehicle (CameraRules::add_vehicle_attrs: plate,
// vehicle_access, speeding, illegal_parking, vehicle in zone, intrusion / line_cross of cars...) and to the LiveView
// box of the vehicle ("attrs"). Display names are normalised here (the model's own spellings "BWM", "Mescedes"...);
// the colour stays the model's id (blue dark golden green light red yellow: the web / Nx name it), the seats id
// ("5_seat") gives the seat count and a body hint (car / suv / van / bus).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "../ordered.hpp"
#include "../protocol.hpp"

namespace aibox {

bool is_vehicle_class(const std::string& cls);        // VEHICLE_CLASSES (car, motorbike)
std::string brand_display(const std::string& raw);     // "BWM" -> "BMW", "Mescedes" -> "Mercedes-Benz"; unknown: as given
std::optional<int> seat_count(const std::string& seat);  // "5_seat" -> 5 ("5" too); nullopt: no leading number
std::string body_type(int seats);                      // <= 5 car, <= 8 suv (SUV / MPV), <= 16 van (van / minibus), bus

struct VehicleAttrs {
    std::string brand_raw;  // the model's label ("BWM"); "" = none
    std::string brand;      // brand_display(brand_raw)
    std::string color;      // model id: blue | dark | golden | green | light | red | yellow
    std::string seat;       // model id: 5_seat | 7_seat | 9_seat | 16_seat | 29_seat | 40_seat
    std::optional<int> seats;
    std::string body;       // body_type(seats): car | suv | van | bus; "" = no seats
    double conf = 0.0;      // the attr's conf (engine: min of brand / color / seat conf)
    long long ts = 0;       // frame of the crop (epoch ms; 0 = not sent)
    std::string model;      // engine model id

    // a "vehicle_attr" attr with at least one of brand / color / seat; nullopt otherwise
    static std::optional<VehicleAttrs> from(const Attr& a);
    // event details.extra fields: brand (display), brand_raw, color, seat, seats, body_type, attr_conf
    json details() const;
    // LiveView box "attrs": {brand (display), color, seat} (the ones known)
    json box() const;
};

class VehicleAttrStore {
public:
    static constexpr double link_s = 1.0;      // a new track this soon where a vehicle track was lost: the same vehicle
    static constexpr double link_dist = 0.35;  // ... centre within this share of the lost box (and 0.5..2 x its area)
    static constexpr double gc_s = 30.0;       // a track not seen this long is forgotten (its vehicle with its last one)
    static constexpr double pending_s = 4.0;   // a car track this young may still get its attributes (LiveView)
    static constexpr size_t max_tracks = 4096;

    // a frame of the camera (its vehicle boxes): first / last seen, links of new tracks, GC
    void on_boxes(long long ts_ms, const std::vector<Obj>& objs);
    // a "vehicle_attr" attr: kept for its vehicle when its conf is at least the one kept; true = kept
    bool on_attr(const Attr& a, long long ts_ms);
    const VehicleAttrs* find(const TrackKey& k) const;  // the attributes of the track's vehicle; nullptr = none yet
    TrackKey root(TrackKey k) const;
    void link(const TrackKey& newer, const TrackKey& older);  // newer joins the vehicle of older
    // a track seen for less than pending_s whose vehicle has no attributes yet
    bool pending(const TrackKey& k, long long ts_ms) const;
    size_t size() const { return tracks_.size() + alias_.size() + attrs_.size(); }
    size_t vehicles() const { return attrs_.size(); }

private:
    struct Track {
        double first = 0.0, last = 0.0;
        Obj box;
        bool has_box = false;  // false: known from an attr only
    };
    std::optional<TrackKey> key_for(const Attr& a) const;
    void gc(double now);

    OrderedDict<TrackKey, Track> tracks_;
    OrderedDict<TrackKey, TrackKey> alias_;       // track -> the track it continues (towards the root)
    OrderedDict<TrackKey, VehicleAttrs> attrs_;   // root track -> the vehicle's attributes
    std::optional<double> last_gc_;
};

}  // namespace aibox
