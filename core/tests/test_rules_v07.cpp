#include "helpers.hpp"
// Ports of runner/tests/test_rules_v07.py: vehicle_access, speed, parking_occupancy, queue, person_down, tailgating,
// heatmap.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace t;

// drawn left -> right: a_to_b = top -> bottom
static json v07_line() { return json::array({json{{"x", 0.0}, {"y", 0.5}}, json{{"x", 1.0}, {"y", 0.5}}}); }

// 60 % of the height
static json v07_road() {
    return json::array({json{{"x", 0.3}, {"y", 0.2}}, json{{"x", 0.7}, {"y", 0.2}}, json{{"x", 0.7}, {"y", 0.8}},
                        json{{"x", 0.3}, {"y", 0.8}}});
}

static Obj v07_car(int track, double x = 0.5, double y = 0.5, double w = 0.1, double h = 0.08,
                   const std::string& cls = "car") {
    return person(track, x, y, w, h, 0.9, false, cls);
}

static Attr v07_plate(int track, const std::string& text, double conf = 0.9, const std::string& cls = "car",
                      std::optional<long long> ts = std::nullopt) {
    Attr a = plate_attr(track, text, conf, cls, ts);
    a.raw["area"] = 2000;
    a.raw["good"] = true;
    return a;
}

using V07Mk = std::function<Obj(int track, double y)>;

static Obj v07_car_y(int track, double y) { return v07_car(track, 0.5, y); }
static Obj v07_person_y(int track, double y) { return person(track, 0.5, y); }

// n frames moving the centre from y0 to y1
static std::vector<Frame> v07_walk(int track, double y0, double y1, int n, const V07Mk& mk_obj = v07_car_y) {
    std::vector<Frame> out;
    for (int i = 0; i < n; ++i) out.push_back({mk_obj(track, y0 + (y1 - y0) * i / (n - 1))});
    return out;
}

static std::vector<Frame> v07_cat(std::vector<Frame> a, const std::vector<Frame>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static std::vector<Event> v07_plus(std::vector<Event> a, const std::vector<Event>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static bool v07_has(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

static bool v07_contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

static bool v07_starts(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

static bool v07_ends(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// ------------------------------------------------------------------ vehicle_access
TEST_CASE("vehicle_access_logs_in_and_out_with_plate_and_stay") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates.push_back({{"plate", "30A12345"}, {"list", "white"}, {"owner", "Anh A"}});
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", v07_line()}}, 1, ctx);
    std::string dir = tmpdir();
    r->counters = std::make_shared<CounterStore>(dir);
    auto ev = run_frames(*r, v07_walk(1, 0.3, 0.7, 10));  // crosses top -> bottom = in, plate not read yet
    CHECK(ev.empty());
    CHECK(r->passes.contains(TrackKey{"car", 1}));
    ev = [&] { auto a_ = r->attr(v07_plate(1, "30A-123.45"), T0 + 1000); auto b_ = r->attr(v07_plate(1, "30A12345"), T0 + 1100); return v07_plus(a_, b_); }();
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.extra["event"] == "in");
    CHECK(e.extra["plate"] == "30A12345");
    CHECK(e.extra["list"] == "white");
    CHECK(e.extra["owner"] == "Anh A");
    CHECK(e.extra["inside"] == 1);
    CHECK(e.title == "Xe vào: 30A-123.45");
    // an hour later the same car leaves (new track): the event carries the stay
    long long later = T0 + 3600000;
    r->attr(v07_plate(7, "30A12345", 0.9, "car", later), later);
    r->attr(v07_plate(7, "30A12345", 0.9, "car", later), later);  // decided before it crosses
    ev = run_frames(*r, v07_walk(7, 0.7, 0.3, 10), 10, later);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["event"] == "out");
    CHECK(ev[0].extra["stay_s"].get<double>() >= 3599);
    CHECK(ev[0].extra["inside"] == 0);
    CHECK(v07_contains(ev[0].title, "(đỗ 1:00:"));
    // the vehicles-inside registry is persisted next to the counters spool
    CHECK(::access((dir + "/vehicle_access_1.json").c_str(), F_OK) == 0);
    rm_rf(dir);
}

TEST_CASE("vehicle_access_unread_plate_logged_at_track_end_and_filters") {
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", v07_line()}});
    auto ev = run_frames(*r, v07_walk(2, 0.3, 0.7, 10));
    ev = v07_plus(ev, run_frames(*r, rep(Frame{}, 120), 10, T0 + 1000));  // track gone (gc after 10 s)
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"].is_null());
    CHECK(v07_contains(ev[0].title, "không đọc được"));
    // alert_on=blacklist: a white car is logged (registry) but raises nothing; a black one always does
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates.push_back({{"plate", "51G99999"}, {"list", "black"}});
    auto rb = mkr<VehicleAccess>("vehicle_access", {{"line", v07_line()}, {"alert_on", "blacklist"}}, 1, ctx);
    run_frames(*rb, v07_walk(3, 0.3, 0.7, 10));
    CHECK([&] { auto a_ = rb->attr(v07_plate(3, "30A12345"), T0 + 1000); auto b_ = rb->attr(v07_plate(3, "30A12345"), T0 + 1100); return v07_plus(a_, b_); }()
              .empty());
    run_frames(*rb, v07_walk(4, 0.3, 0.7, 10), 10, T0 + 2000);
    ev = [&] { auto a_ = rb->attr(v07_plate(4, "51G99999"), T0 + 3000); auto b_ = rb->attr(v07_plate(4, "51G99999"), T0 + 3100); return v07_plus(a_, b_); }();
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].severity == "critical");
    CHECK(ev[0].extra["list"] == "black");
}

TEST_CASE("vehicle_access_overstay_once_and_requires_plate_models") {
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", v07_line()}, {"max_stay_h", 1}});
    run_frames(*r, v07_walk(1, 0.3, 0.7, 10));
    r->attr(v07_plate(1, "30A12345"), T0 + 1000);
    r->attr(v07_plate(1, "30A12345"), T0 + 1100);
    auto ev = [&] { auto a_ = run_frames(*r, rep(Frame{}, 3), 10, T0 + 3700000); auto b_ = run_frames(*r, rep(Frame{}, 3), 10, T0 + 3800000); return v07_plus(a_, b_); }();
    std::vector<std::string> kinds;
    for (const auto& e : ev) kinds.push_back(py_str(get_or_null(e.extra, "event")));
    CHECK(kinds == std::vector<std::string>{"overstay"});
    REQUIRE(!ev.empty());
    CHECK(v07_contains(ev[0].title, "30A-123.45"));
    auto req = rule_requires({{"type", "vehicle_access"}, {"config", {{"classes", json::array({"car"})}}}});
    CHECK(v07_has(req, "plate:detect"));
    CHECK(v07_has(req, "plate:read"));
    CHECK(v07_has(req, "detect:car"));
    CHECK(mkr<VehicleAccess>("vehicle_access", json::object())->active(T0) == false);  // no line drawn: idle
}

// ------------------------------------------------------------------ speed
TEST_CASE("speed_measured_across_the_zone_and_alerts_over_the_limit") {
    auto r = mkr<SpeedZone>("speed", {{"polygon", v07_road()}, {"distance_m", 20}, {"speed_limit_kmh", 30}});
    // 0.1 -> 0.9 in 2 s at 10 fps: inside 0.2..0.8 for ~1.5 s over the full zone -> 20 m / 1.5 s = 48 km/h
    auto ev = run_frames(*r, v07_walk(1, 0.1, 0.9, 21));
    ev = v07_plus(ev, run_frames(*r, rep({v07_car(1, 0.5, 0.95)}, 10), 10, T0 + 2100));
    REQUIRE(ev.size() == 1);
    double v = ev[0].extra["speed_kmh"].get<double>();
    CHECK(v > 42);
    CHECK(v < 54);
    CHECK(ev[0].extra["limit_kmh"] == 30);
    CHECK(v07_starts(ev[0].title, "Vượt tốc độ"));
    // slow car: measured (label + counter) but no event
    auto r2 = mkr<SpeedZone>("speed", {{"polygon", v07_road()}, {"distance_m", 20}, {"speed_limit_kmh", 30}});
    ev = [&] { auto a_ = run_frames(*r2, v07_walk(2, 0.1, 0.9, 81)); auto b_ = run_frames(*r2, rep({v07_car(2, 0.5, 0.95)}, 10), 10, T0 + 8100); return v07_plus(a_, b_); }();
    CHECK(ev.empty());
    CHECK(r2->count == 1);
    REQUIRE(r2->labels.count(TrackKey{"car", 2}) == 1);
    CHECK(v07_ends(r2->labels.at(TrackKey{"car", 2}), "km/h"));
    CHECK(v07_starts(r2->labels.at(TrackKey{"car", 2}), "Ô tô - "));
    // live label (2026-11-23): the vehicle type + the speed so far while still in the zone, none right at the entry
    auto r3 = mkr<SpeedZone>("speed", {{"polygon", v07_road()}, {"distance_m", 20}, {"speed_limit_kmh", 30}});
    run_frames(*r3, v07_walk(3, 0.1, 0.25, 3));
    CHECK(r3->labels.count(TrackKey{"car", 3}) == 0);
    run_frames(*r3, v07_walk(3, 0.3, 0.6, 8), 10, T0 + 300);
    REQUIRE(r3->labels.count(TrackKey{"car", 3}) == 1);
    CHECK(v07_starts(r3->labels.at(TrackKey{"car", 3}), "Ô tô - "));
    CHECK(v07_ends(r3->labels.at(TrackKey{"car", 3}), " km/h"));
    CHECK(r3->count == 0);  // not measured yet
}

TEST_CASE("speed_skips_partial_traversal_and_reads_plate_when_asked") {
    auto r = mkr<SpeedZone>("speed", {{"polygon", v07_road()}, {"distance_m", 20}, {"speed_limit_kmh", 10}});
    // appears in the middle of the zone: covers < 60 % of it -> not measured
    auto ev = [&] { auto a_ = run_frames(*r, v07_walk(1, 0.55, 0.9, 8)); auto b_ = run_frames(*r, rep({v07_car(1, 0.5, 0.95)}, 10), 10, T0 + 800); return v07_plus(a_, b_); }();
    CHECK(ev.empty());
    CHECK(r->count == 0);
    auto rp = mkr<SpeedZone>("speed", {{"polygon", v07_road()}, {"distance_m", 20}, {"speed_limit_kmh", 10},
                                       {"read_plate", true}, {"classes", json::array({"car"})}});
    CHECK(v07_has(rule_requires({{"type", "speed"}, {"config", rp->cfg}}), "plate:read"));
    run_frames(*rp, v07_walk(1, 0.1, 0.5, 6));
    rp->attr(v07_plate(1, "30A12345"), T0 + 600);
    ev = [&] { auto a_ = run_frames(*rp, v07_walk(1, 0.5, 0.95, 10), 10, T0 + 600); auto b_ = run_frames(*rp, rep({v07_car(1, 0.5, 0.95)}, 10), 10, T0 + 1600); return v07_plus(a_, b_); }();
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "30A12345");
}

// ------------------------------------------------------------------ parking_occupancy
TEST_CASE("parking_full_and_free_with_stay_and_sustain") {
    auto r = mkr<ParkingOccupancy>("parking_occupancy",
                                   {{"polygon", square()}, {"capacity", 2}, {"min_stay_s", 2}, {"sustain_s", 1}});
    Frame parked{v07_car(1, 0.3), v07_car(2, 0.6)};
    auto ev = run_frames(*r, rep(parked, 50));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "full");
    CHECK(ev[0].extra["free"] == 0);
    REQUIRE(!r->texts.empty());
    CHECK(v07_contains(r->texts[0], "Còn trống 0"));
    ev = run_frames(*r, rep({v07_car(1, 0.3)}, 30), 10, T0 + 5000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "free");
    CHECK(ev[0].extra["free"] == 1);
    // a car just driving through never counts as parked
    auto r2 = mkr<ParkingOccupancy>("parking_occupancy",
                                    {{"polygon", square()}, {"capacity", 1}, {"min_stay_s", 5}, {"sustain_s", 0}});
    CHECK(run_frames(*r2, v07_walk(5, 0.1, 0.9, 30)).empty());
}

// ------------------------------------------------------------------ queue
TEST_CASE("queue_length_and_long_wait") {
    auto r = mkr<QueueMonitor>("queue", {{"polygon", square()}, {"max_people", 2}, {"sustain_s", 2}, {"max_wait_s", 5}});
    Frame people;
    for (int i = 1; i < 4; ++i) people.push_back(person(i, 0.3 + 0.1 * i));
    auto ev = run_frames(*r, rep(people, 70));  // 7 s
    int n_long = 0, n_wait = 0;
    for (const auto& e : ev) {
        std::string kind = e.title.substr(0, e.title.find(" ("));
        if (kind == "Hàng chờ quá dài") ++n_long;
        if (kind == "Khách chờ quá lâu") ++n_wait;
    }
    CHECK(n_long == 1);
    CHECK(n_wait == 3);
    REQUIRE(!r->texts.empty());
    CHECK(v07_contains(r->texts[0], "3 người"));
    // people leave: their waits are averaged
    run_frames(*r, rep(Frame{}, 120), 10, T0 + 7000);  // tracks end (gc after 10 s)
    REQUIRE(r->avg_wait().has_value());
    CHECK(*r->avg_wait() > 6);
}

// ------------------------------------------------------------------ person_down
// 16:9 frame: pixel ratio (0.2*16/9)/0.15 = 2.4
static Obj v07_lying(int track, double x = 0.5, double y = 0.7) { return person(track, x, y, 0.2, 0.15); }

TEST_CASE("person_down_after_standing_and_not_for_people_lying_from_the_start") {
    auto r = mkr<PersonDown>("person_down", {{"min_down_s", 3}});
    auto stand = rep({person(1, 0.5, 0.6, 0.05, 0.3)}, 10);
    auto ev = run_frames(*r, v07_cat(stand, rep({v07_lying(1)}, 50)));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title == "Phát hiện người ngã");
    CHECK(ev[0].extra["fall"] == true);
    CHECK(ev[0].severity == "critical");
    auto r2 = mkr<PersonDown>("person_down", {{"min_down_s", 3}});
    CHECK(run_frames(*r2, rep({v07_lying(2)}, 60)).empty());  // never seen standing
    auto r3 = mkr<PersonDown>("person_down", {{"min_down_s", 3}, {"require_fall", false}});
    ev = run_frames(*r3, rep({v07_lying(3)}, 60));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title == "Người nằm bất động");
}

TEST_CASE("person_down_frame_aspect_from_boxes") {
    std::shared_ptr<PersonDown> r = mkr<PersonDown>("person_down", {{"min_down_s", 1}, {"require_fall", false}});
    std::vector<std::shared_ptr<Rule>> rules{r};
    CameraRules cr("3", rules);
    Obj o = person(1, 0.5, 0.5, 0.15, 0.2);  // square-ish: lying in 16:9 (ratio 1.33), not in a 9:16 portrait frame (0.42)
    cr.on_boxes(boxes_msg(T0, {o}, "3", 720, 1280));
    CHECK(r->frame_aspect < 1);
    CHECK(r->ratio(o) < 1.1);
}

// ------------------------------------------------------------------ tailgating
TEST_CASE("tailgating_stranger_follows_employee") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->employees.push_back({{"id", 11}, {"name", "Nguyễn Văn A"}, {"code", "NV01"}, {"embeddings", {unit(1)}}});
    auto r = mkr<Tailgating>("tailgating", {{"line", v07_line()}, {"window_s", 3}, {"decide_wait_s", 2}}, 1, ctx);
    r->attr(face(1, unit(1), T0), T0);  // employee A recognised
    std::vector<Frame> frames;
    for (int i = 0; i < 12; ++i) frames.push_back({person(1, 0.5, 0.3 + 0.04 * i), person(2, 0.6, 0.25 + 0.04 * i)});
    auto ev = run_frames(*r, v07_cat(frames, rep(Frame{}, 60)));
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.extra["known_names"] == json::array({"Nguyễn Văn A"}));
    CHECK(e.extra["unrecognised_count"] == 1);
    CHECK(e.track == std::optional<int>(2));
    CHECK(v07_starts(e.title, "Đi theo đuôi"));
}

TEST_CASE("tailgating_alone_or_all_known_is_fine") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->employees.push_back({{"id", 11}, {"name", "A"}, {"embeddings", {unit(1)}}});
    ctx->employees.push_back({{"id", 12}, {"name", "B"}, {"embeddings", {unit(2)}}});
    auto r = mkr<Tailgating>("tailgating", {{"line", v07_line()}, {"window_s", 3}, {"decide_wait_s", 2}}, 1, ctx);
    r->attr(face(1, unit(1), T0), T0);
    r->attr(face(2, unit(2), T0), T0);
    std::vector<Frame> frames;
    for (int i = 0; i < 12; ++i) frames.push_back({person(1, 0.5, 0.3 + 0.04 * i), person(2, 0.6, 0.3 + 0.04 * i)});
    CHECK(run_frames(*r, v07_cat(frames, rep(Frame{}, 60))).empty());
    auto r2 = mkr<Tailgating>("tailgating", {{"line", v07_line()}}, 1, ctx);
    CHECK(run_frames(*r2, v07_cat(v07_walk(5, 0.3, 0.7, 12, v07_person_y), rep(Frame{}, 100))).empty());  // one stranger alone
}

// ------------------------------------------------------------------ heatmap
TEST_CASE("heatmap_accumulates_presence_seconds_at_the_ground_point") {
    auto store = std::make_shared<CounterStore>();
    auto r = mkr<Heatmap>("heatmap", {{"classes", json::array({"person", "car"})}});
    r->counters = store;
    // a person standing at x 0.5, feet at y 0.6 for 3 s at 10 fps, a car moving along the bottom
    std::vector<Frame> frames;
    for (int i = 0; i < 31; ++i)
        frames.push_back({person(1, 0.5, 0.5, 0.05, 0.2), v07_car(2, 0.1 + 0.02 * i, 0.9, 0.1, 0.08),
                          person(3, 0.5, 0.5, 0.05, 0.2, 0.9, true)});
    run_frames(*r, frames);
    json items = store->take(std::nullopt, true);
    std::map<std::string, std::map<int, double>> cells;
    for (const auto& it : items) {
        CHECK(it["heat"]["grid"] == json::array({48, 27}));
        for (auto c = it["heat"]["cells"].begin(); c != it["heat"]["cells"].end(); ++c)
            for (auto i = c.value().begin(); i != c.value().end(); ++i)
                cells[c.key()][std::stoi(i.key())] += i.value().get<double>();
    }
    int feet = static_cast<int>(0.6 * 27) * 48 + static_cast<int>(0.5 * 48);
    CHECK(cells["person"].size() == 1);  // the held box adds nothing
    CHECK(std::fabs(cells["person"][feet] - 3.0) < 0.05);
    double car_sum = 0;
    for (const auto& kv : cells["car"]) car_sum += kv.second;
    CHECK(std::fabs(car_sum - 3.0) < 0.05);
    CHECK(cells["car"].size() > 5);  // spread along its path
    for (const auto& it : items) {
        CHECK(it["in_count"] == 0);
        CHECK(it["samples"] == 0);
    }
}

TEST_CASE("heatmap_survives_the_spool") {
    std::string dir = tmpdir();
    json sent = json::array();
    auto store = std::make_shared<CounterStore>(dir, [&](const json& items) {
        for (const auto& i : items) sent.push_back(i);
    });
    auto r = mkr<Heatmap>("heatmap", json::object());
    r->counters = store;
    run_frames(*r, rep({person(1)}, 11));
    CHECK(store->flush(std::nullopt, true));
    REQUIRE(!sent.empty());
    CHECK(sent[0].contains("heat"));
    // a failed spool write is restored into memory with its cells
    store->restore(json::array({sent[0]}));
    json again = store->take(std::nullopt, true);
    REQUIRE(!again.empty());
    CHECK(again[0]["heat"]["cells"] == sent[0]["heat"]["cells"]);
    rm_rf(dir);
}
