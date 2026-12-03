#include "helpers.hpp"
// Ports of the non-face tests of runner/tests/test_high_v09.py and runner/tests/test_medium_v09.py (the face tests
// of those files are in test_face_rules.cpp).
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace t;

static json v09_line() { return json::array({json{{"x", 0.0}, {"y", 0.5}}, json{{"x", 1.0}, {"y", 0.5}}}); }

static json v09_full() {
    return json::array({json{{"x", 0}, {"y", 0}}, json{{"x", 1}, {"y", 0}}, json{{"x", 1}, {"y", 1}},
                        json{{"x", 0}, {"y", 1}}});
}

static Obj v09_car(int track, double x = 0.5, double y = 0.5, double w = 0.1, double h = 0.08,
                   const std::string& cls = "car") {
    return person(track, x, y, w, h, 0.9, false, cls);
}

using V09Mk = std::function<Obj(int track, double y)>;

static Obj v09_person_y(int track, double y) { return person(track, 0.5, y); }

// n frames moving the centre from y0 to y1 (test_high_v09.walk: person by default)
static std::vector<Frame> v09_walk(int track, double y0, double y1, int n, const V09Mk& mk_obj = v09_person_y) {
    std::vector<Frame> out;
    for (int i = 0; i < n; ++i) out.push_back({mk_obj(track, y0 + (y1 - y0) * i / (n - 1))});
    return out;
}

static std::vector<Event> v09_plus(std::vector<Event> a, const std::vector<Event>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static std::vector<int> v09_tracks(const std::vector<Event>& ev) {
    std::vector<int> out;
    for (const auto& e : ev) out.push_back(e.track.value_or(-1));
    return out;
}

static bool v09_contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

static Attr v09_plate(int track, const std::string& text, const std::string& cls) {
    Attr a = plate_attr(track, text, 0.9, cls);
    a.raw["area"] = 2000;
    return a;
}

// ------------------------------------------------------------------ test_high_v09.py
TEST_CASE("line_cross_every_person_gets_an_event_cooldown_spaces_notifications") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", v09_line()}, {"cooldown_s", 5}, {"notify", true}});
    auto a = v09_walk(1, 0.3, 0.7, 10);
    auto b = v09_walk(2, 0.3, 0.7, 10, [](int track, double y) { return person(track, 0.2, y); });
    std::vector<Frame> frames;
    for (size_t i = 0; i < a.size(); ++i) frames.push_back({a[i][0], b[i][0]});
    auto ev = run_frames(*r, frames);
    auto tracks = v09_tracks(ev);
    std::sort(tracks.begin(), tracks.end());
    CHECK(tracks == std::vector<int>{1, 2});  // was: the 2nd crossing in 5 s had no event
    std::vector<bool> notes;
    for (const auto& e : ev) notes.push_back(e.notify);
    std::sort(notes.begin(), notes.end());
    CHECK(notes == std::vector<bool>{false, true});  // one Telegram message per 5 s
}

TEST_CASE("vehicle_detect_cars_30s_apart_are_not_dropped") {
    auto r = mkr<VehicleDetect>("vehicle_detect", {{"polygon", square()}});  // common cooldown 30 s
    auto ev = run_frames(*r, rep({v09_car(1)}, 3));
    ev = v09_plus(ev, run_frames(*r, rep({v09_car(2, 0.3)}, 3), 10, T0 + 5000));
    CHECK(v09_tracks(ev) == std::vector<int>{1, 2});
}

// Python: a car + truck track of one vehicle (coco6). vehicle_det (R1) has car / motorbike: the same overlap rule
TEST_CASE("vehicle_access_two_class_tracks_of_one_vehicle_cross_once") {
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", v09_line()}});
    std::string dir = tmpdir();
    r->counters = std::make_shared<CounterStore>(dir);
    auto a = v09_walk(1, 0.3, 0.7, 10, [](int track, double y) { return v09_car(track, 0.5, y); });
    auto b = v09_walk(9, 0.3, 0.7, 10, [](int track, double y) { return v09_car(track, 0.5, y, 0.1, 0.08, "motorbike"); });
    std::vector<Frame> frames;
    for (size_t i = 0; i < a.size(); ++i) frames.push_back({a[i][0], b[i][0]});
    run_frames(*r, frames);
    // one pass, snapshot at the crossing
    CHECK(r->passes.keys() == std::vector<TrackKey>{TrackKey{"car", 1}});
    CHECK(r->shot_wanted == std::vector<TrackKey>{TrackKey{"car", 1}});
    REQUIRE(r->passes.contains(TrackKey{"car", 1}));
    long long cross_ts = r->passes.at(TrackKey{"car", 1}).second;
    auto ev = r->attr(v09_plate(9, "30A12345", "motorbike"), T0 + 1500);
    ev = v09_plus(ev, r->attr(v09_plate(1, "30A12345", "car"), T0 + 1600));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].ts == cross_ts);
    CHECK(ev[0].extra["event"] == "in");
    CHECK(r->counters->today(r->id, T0).first == 1);
    rm_rf(dir);
}

TEST_CASE("vehicle_access_lost_after_crossing_logged_in_a_second") {
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", v09_line()}});
    std::string dir = tmpdir();
    r->counters = std::make_shared<CounterStore>(dir);
    run_frames(*r, v09_walk(2, 0.3, 0.7, 10, [](int track, double y) { return v09_car(track, 0.5, y); }));
    auto ev = run_frames(*r, rep(Frame{}, 15), 10, T0 + 1000);  // gone, no plate read
    REQUIRE(ev.size() == 1);
    CHECK(v09_contains(ev[0].title, "không đọc được"));
    CHECK(ev[0].ts < T0 + 1000);
    rm_rf(dir);
}

TEST_CASE("illegal_parking_keeps_its_timer_across_track_changes") {
    auto r = mkr<IllegalParking>("illegal_parking", {{"polygon", square()}, {"dwell_s", 20}});
    auto ev = run_frames(*r, rep({v09_car(1)}, 100));                                   // 10 s parked as car 1
    ev = v09_plus(ev, run_frames(*r, rep(Frame{}, 150), 10, T0 + 10000));               // occluded 15 s: track 1 GC'd
    ev = v09_plus(ev, run_frames(*r, rep({v09_car(2, 0.5, 0.5, 0.1, 0.08)}, 120), 10, T0 + 25000));  // re-found as car 2
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].track == std::optional<int>(2));
    CHECK(ev[0].ts < T0 + 26500);  // 20 s after it parked, not 20 s later
}

TEST_CASE("person_down_detected_across_an_id_switch") {
    auto r = mkr<PersonDown>("person_down", {{"min_down_s", 2}});
    auto standing = rep({person(1, 0.5, 0.5, 0.05, 0.2)}, 10);
    auto lying = rep({person(2, 0.5, 0.55, 0.12, 0.06)}, 40);  // the fall: a new track id
    auto ev = [&] { auto a_ = run_frames(*r, standing); auto b_ = run_frames(*r, lying, 10, T0 + 1000); return v09_plus(a_, b_); }();
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["fall"] == true);
}

// ------------------------------------------------------------------ test_medium_v09.py
TEST_CASE("loitering_dwell_survives_an_id_switch") {
    auto r = mkr<Loitering>("loitering", {{"polygon", square()}, {"dwell_s", 6}});
    auto ev = run_frames(*r, rep({person(1)}, 40));                                  // 4 s as track 1
    ev = v09_plus(ev, run_frames(*r, rep({person(2, 0.51)}, 30), 10, T0 + 4100));   // re-found as track 2
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].track == std::optional<int>(2));
    CHECK(ev[0].extra["dwell_s"].get<double>() >= 6);
}

TEST_CASE("queue_wait_is_one_wait_across_an_id_switch") {
    auto r = mkr<QueueMonitor>("queue", {{"polygon", square()}, {"max_wait_s", 8}, {"max_people", 9}});
    auto ev = run_frames(*r, rep({person(1)}, 50));
    ev = v09_plus(ev, run_frames(*r, rep({person(2, 0.51)}, 40), 10, T0 + 5100));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["wait_s"].get<double>() >= 8);
}

TEST_CASE("crowd_ignores_held_boxes_and_bridges_a_dip") {
    auto r = mkr<CrowdCount>("crowd_count", {{"polygon", v09_full()}, {"max_count", 2}, {"sustain_s", 2}});
    Frame three;
    for (int i = 0; i < 3; ++i) three.push_back(person(i, 0.2 + 0.2 * i));
    // an ID switch: old box held
    Frame held{person(1, 0.4), person(2, 0.6), person(7, 0.2, 0.5, 0.05, 0.2, 0.9, true)};
    CHECK(run_frames(*r, rep(held, 30)).empty());  // 2 real people: no crowd
    auto ev = run_frames(*r, rep(three, 15), 10, T0 + 3000);
    ev = v09_plus(ev, run_frames(*r, rep(Frame(three.begin(), three.begin() + 2), 2), 10, T0 + 4500));  // one missed frame pair
    ev = v09_plus(ev, run_frames(*r, rep(three, 10), 10, T0 + 4700));
    CHECK(ev.size() == 1);
}

// Python: car + truck tracks of one parked vehicle (coco6); vehicle_det: car + motorbike, both classes configured
TEST_CASE("parking_counts_a_two_class_vehicle_once_and_keeps_its_time") {
    auto r = mkr<ParkingOccupancy>("parking_occupancy", {{"polygon", v09_full()}, {"capacity", 2}, {"min_stay_s", 2},
                                                         {"sustain_s", 0}, {"classes", {"car", "motorbike"}}});
    Frame both{v09_car(1), v09_car(9, 0.505, 0.5, 0.1, 0.08, "motorbike"), v09_car(3, 0.2)};
    run_frames(*r, rep(both, 30));
    CHECK(r->parked == 2);  // not 3
    run_frames(*r, rep({v09_car(1), v09_car(3, 0.2)}, 3), 10, T0 + 3000);
    run_frames(*r, rep({v09_car(4, 0.5, 0.5, 0.1, 0.08, "motorbike"), v09_car(3, 0.2)}, 3), 10, T0 + 3400);  // car 1 re-tracked (other class)
    CHECK(r->parked == 2);
}

TEST_CASE("speed_measured_when_lost_inside_and_across_an_id_switch") {
    json zone = json::array({json{{"x", 0}, {"y", 0.2}}, json{{"x", 1}, {"y", 0.2}}, json{{"x", 1}, {"y", 0.8}},
                             json{{"x", 0}, {"y", 0.8}}});
    auto r = mkr<SpeedZone>("speed", {{"polygon", zone}, {"distance_m", 20}, {"speed_limit_kmh", 10}});
    std::vector<Frame> seq;
    for (int i = 0; i < 8; ++i) seq.push_back({v09_car(1, 0.5, 0.22 + 0.04 * i)});   // half way as track 1
    for (int i = 8; i < 15; ++i) seq.push_back({v09_car(2, 0.5, 0.22 + 0.04 * i)});  // re-found as track 2, then lost
    auto ev = [&] { auto a_ = run_frames(*r, seq); auto b_ = run_frames(*r, rep(Frame{}, 15), 10, T0 + 1500); return v09_plus(a_, b_); }();
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].ts < T0 + 3000);
    CHECK(ev[0].extra["speed_kmh"].get<double>() > 10);
}

TEST_CASE("foot_point_option") {
    Obj tall = person(1, 0.5, 0.15, 0.05, 0.2);  // centre 0.15 (outside the 0.2-0.8 square), feet at 0.25 (inside)
    CHECK(run_frames(*mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 0}}), rep({tall}, 5))
              .empty());
    CHECK(run_frames(*mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 0}, {"anchor", "foot"}}),
                     rep({tall}, 5))
              .size() == 1);
}
