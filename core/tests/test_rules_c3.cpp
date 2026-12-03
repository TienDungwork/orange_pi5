// C3: the non-face rules on master's architecture - per-track state eviction for every rule type, class routing
// (vehicle_det car / motorbike, legacy bus / truck configs), bounds on configs / polygons / counters, scene event
// images.
#include "helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "api.hpp"
#include "events.hpp"
#include "image.hpp"

using namespace t;

namespace {

struct TypeCase {
    const char* type;
    const char* cls;
    json config;
};

std::vector<TypeCase> all_types() {
    json line = json::array({{{"x", 0.0}, {"y", 0.5}}, {{"x", 1.0}, {"y", 0.5}}});
    json common = {{"track_cooldown_s", 5}, {"cooldown_s", 0}};
    auto with = [&](json extra) {
        json c = common;
        for (auto it = extra.begin(); it != extra.end(); ++it) c[it.key()] = it.value();
        return c;
    };
    return {
        {"intrusion", "person", with({{"polygon", full()}, {"min_duration_s", 0}})},
        {"loitering", "person", with({{"polygon", full()}, {"dwell_s", 0.3}})},
        {"crowd_count", "person", with({{"polygon", full()}, {"max_count", 1}})},
        {"line_cross", "person", with({{"line", line}, {"create_events", true}})},
        {"staff_absent", "person", with({{"polygon", full()}, {"absent_s", 1}, {"present_s", 0}})},
        {"queue", "person", with({{"polygon", full()}, {"max_people", 1}, {"sustain_s", 0}, {"max_wait_s", 0.3}})},
        {"person_down", "person", with({{"min_down_s", 1}})},
        {"heatmap", "person", with({})},
        {"fire_smoke", "fire", with({{"min_frames", 1}})},
        {"tailgating", "person", with({{"line", line}, {"window_s", 1}, {"decide_wait_s", 1}})},
        {"vehicle_detect", "car", with({{"polygon", full()}})},
        {"illegal_parking", "car", with({{"polygon", full()}, {"dwell_s", 0.3}, {"max_move", 0.5}})},
        {"plate_recognition", "car", with({{"alert_on", "all"}})},
        {"vehicle_access", "car", with({{"line", line}})},
        {"speed", "car", with({{"polygon", json::array({{0.0, 0.3}, {1.0, 0.3}, {1.0, 0.7}, {0.0, 0.7}})},
                               {"distance_m", 20}, {"speed_limit_kmh", 5}, {"read_plate", true}})},
        {"parking_occupancy", "car", with({{"polygon", full()}, {"capacity", 1}, {"min_stay_s", 0}, {"sustain_s", 0}})},
    };
}

// entries a rule legitimately keeps after its tracks are gone: per-plate dedupe times, vehicles parked inside the
// gate (vehicle_access), the last 50 queue waits - all bounded (plates.hpp / traffic.hpp / people.hpp)
size_t kept_by_design(const Rule& r) {
    size_t n = 0;
    if (auto* p = dynamic_cast<const PlateRecognition*>(&r)) n += p->plate_last.size();
    if (auto* v = dynamic_cast<const VehicleAccess*>(&r)) n += v->inside ? v->inside->size() : 0;
    if (auto* q = dynamic_cast<const QueueMonitor*>(&r)) n += q->waits.size();
    return n;
}

}  // namespace

TEST_CASE("every rule type: per-track state is evicted when the tracks end (C3)") {
    for (const auto& tc : all_types()) {
        INFO(std::string(tc.type));
        auto built = build_rule({{"id", 77}, {"camera_id", 3}, {"type", tc.type}, {"config", tc.config}},
                                std::make_shared<RuleContext>());
        REQUIRE(built);
        std::shared_ptr<Rule> r(std::move(built));
        std::string dir = tmpdir();
        r->counters = std::make_shared<CounterStore>(dir + "/counters");
        CameraRules cr("3", {r});
        size_t events = 0, peak = 0;
        const int tracks = 200;
        const int frames = tracks * 5 + 20;
        for (int i = 0; i < frames; ++i) {  // a new track every 0.5 s, each visible 2 s (20 frames)
            long long ts = T0 + 100LL * i;
            Frame f;
            for (int k = std::max(0, (i - 19) / 5); k <= i / 5 && k < tracks; ++k) {
                int age = i - 5 * k;
                if (age < 0 || age >= 20) continue;
                double y = 0.2 + 0.6 * age / 19.0, x = 0.1 + 0.1 * (k % 8);
                bool lying = std::string(tc.type) == "person_down" && age >= 5;
                f.push_back(lying ? person(k, x, 0.5, 0.2, 0.06, 0.9, false, tc.cls)
                                  : person(k, x, y, 0.05, 0.2, 0.9, false, tc.cls));
            }
            events += cr.on_boxes(boxes_msg(ts, f)).size();
            if (std::string(tc.cls) == "car" && i % 5 == 4) {  // plate reads of the newest vehicle
                char plate[16];
                std::snprintf(plate, sizeof plate, "30A%05d", i / 5);
                for (int n = 0; n < 2; ++n) events += cr.on_attr(plate_attr(i / 5, plate, 0.9, "car", ts)).size();
            }
            peak = std::max(peak, r->state_size());
        }
        CHECK(peak > 10);
        // 70 s later (past track_gc_s, track_cooldown_s and illegal_parking's spot_keep_s): only bounded leftovers
        for (int j = 0; j < 70; ++j) events += cr.on_boxes(boxes_msg(T0 + 100LL * frames + 1000LL * (j + 1), {})).size();
        // the rule did something with these tracks (heatmap: no events; tailgating: nobody recognised, no passage
        // with a registered person)
        std::string ty = tc.type;
        if (ty != "heatmap" && ty != "tailgating") CHECK(events > 0);
        if (r->state_size() != kept_by_design(*r))
            MESSAGE(std::string(tc.type) << ": state " << r->state_size() << " seen " << r->seen.size() << " boxes " << r->boxes.size() << " labels " << r->labels.size()
                            << " violating " << r->violating.size());
        CHECK(r->state_size() - kept_by_design(*r) == 0);
        CHECK(r->state_size() <= 300);
        rm_rf(dir);
    }
}

TEST_CASE("vehicle classes: vehicle_det car / motorbike, legacy bus / truck configs read as car (C3)") {
    CHECK(VEHICLE_CLASSES == std::vector<std::string>{"car", "motorbike"});
    auto pr = mkr<PlateRecognition>("plate_recognition", json::object());
    CHECK(pr->classes == std::set<std::string>{"car", "motorbike"});
    auto old = mkr<PlateRecognition>("plate_recognition", {{"classes", {"bicycle", "bus", "truck", "motorbike"}}});
    CHECK(old->classes == std::set<std::string>{"car", "motorbike"});
    CHECK(mkr<ParkingOccupancy>("parking_occupancy", json::object())->classes == std::set<std::string>{"car"});
    CHECK(mkr<IllegalParking>("illegal_parking", json::object())->classes == std::set<std::string>{"car"});
    CHECK(mkr<SpeedZone>("speed", json::object())->classes == std::set<std::string>{"car", "motorbike"});
    CHECK(rule_requires({{"type", "parking_occupancy"}, {"config", {{"classes", {"car", "truck", "bus"}}}}}) ==
          std::vector<std::string>{"detect:car"});
    CHECK(rule_requires({{"type", "speed"}, {"config", {{"read_plate", true}}}}) ==
          std::vector<std::string>{"detect:car", "detect:motorbike", "plate:detect", "plate:read"});
    CHECK(rule_requires({{"type", "fire_smoke"}, {"config", json::object()}}) ==
          std::vector<std::string>{"detect:fire", "detect:smoke"});
    // a person / vehicle line: both pipelines
    CHECK(rule_requires({{"type", "line_cross"}, {"config", {{"classes", {"person", "truck"}}}}}) ==
          std::vector<std::string>{"detect:person", "detect:car"});
    // the truck of an old engine / replay is not a candidate any more
    auto vd = mkr<VehicleDetect>("vehicle_detect", {{"polygon", full()}, {"min_duration_s", 0}});
    CHECK(run_frames(*vd, {{person(1, 0.5, 0.5, 0.2, 0.1, 0.9, false, "truck")}}).empty());
    CHECK(run_frames(*vd, {{person(2, 0.5, 0.5, 0.2, 0.1, 0.9, false, "car")}}).size() == 1);
}

TEST_CASE("fire_smoke at the frame rate of its own pipeline (15 fps): min_frames within window_s (C3)") {
    auto r = mkr<FireSmoke>("fire_smoke", {{"min_frames", 5}, {"window_s", 2}});
    Obj fire = obj_at(0.4, 0.4, 0.1, 0.1, "fire", 0.8, 900);
    // 4 frames with fire at 15 fps, then nothing: not enough
    CHECK(run_frames(*r, rep({fire}, 4), 15).empty());
    CHECK(run_frames(*r, rep({}, 40), 15, T0 + 300).empty());
    // a burst of 5 frames: one event, then the rule cooldown (60 s)
    auto ev = run_frames(*r, rep({fire}, 30), 15, T0 + 10000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title == "Phát hiện cháy");
    CHECK(ev[0].extra["frames"] == 5);
    // bounds: absurd configs never grow the hit list past max_hits
    auto big = mkr<FireSmoke>("fire_smoke", {{"min_frames", 1e12}, {"window_s", "inf"}});
    CHECK(big->min_frames == static_cast<int>(FireSmoke::max_hits));
    run_frames(*big, rep({fire}, 5000), 15);
    CHECK(big->hit_ts.size() == FireSmoke::max_hits);
}

TEST_CASE("bounds: polygons, plate texts, illegal parking spots, counter buckets / heat cells (C3)") {
    // a polygon of 10000 vertices keeps the first MAX_POINTS; NaN / inf vertices are dropped
    json many = json::array();
    for (int i = 0; i < 10000; ++i) many.push_back({std::cos(i * 0.001) * 0.4 + 0.5, std::sin(i * 0.001) * 0.4 + 0.5});
    CHECK(to_points(many).size() == MAX_POINTS);
    json nan_poly = json::array({{0.1, 0.1}, {"nan", 0.5}, {0.9, 0.1}, {0.9, "inf"}, {0.5, 0.9}});
    auto pg = polygon_or_none(nan_poly);
    REQUIRE(pg);
    CHECK(pg->size() == 3);
    // plate texts per vehicle: one best read however many texts it was read as (a parked car read every 0.15 s)
    auto pr = mkr<PlateRecognition>("plate_recognition", {{"alert_on", "all"}});
    run_frames(*pr, {{person(1, 0.5, 0.5, 0.2, 0.1, 0.9, false, "car")}});
    size_t peak = 0;
    for (int i = 0; i < 500; ++i) {
        char t[16];
        std::snprintf(t, sizeof t, "51G%05d", i);
        pr->attr(plate_attr(1, t, 0.5, "car", T0), T0);
        peak = std::max(peak, pr->state_size());
    }
    CHECK(pr->best_read.size() == 1);
    CHECK(pr->reads.at({"car", 1}) == 500);
    CHECK(peak == pr->state_size());
    // illegal parking: stationary vehicles whose track ended are remembered at most max_spots times
    auto ip = mkr<IllegalParking>("illegal_parking", {{"polygon", full()}, {"dwell_s", 1000}});
    for (int k = 0; k < 400; ++k) {
        long long t0 = T0 + 1000LL * k;
        run_frames(*ip, rep({person(k, 0.5, 0.5, 0.2, 0.1, 0.9, false, "car")}, 2), 10, t0);
        run_frames(*ip, rep({}, 1), 10, t0 + 11000);  // gone (past track_gc_s): a spot
    }
    CHECK(ip->spots.size() <= IllegalParking::max_spots);
    // counter buckets: a camera clock jumping a minute per frame cannot grow memory without limit
    CounterStore store;
    for (long long i = 0; i < static_cast<long long>(MAX_BUCKETS) + 500; ++i) store.add_sample(5, 3, T0 + i * BUCKET_MS, 1);
    CHECK(store.metrics()["buckets"] == MAX_BUCKETS);
    // heat cells outside the grid are dropped
    CounterStore heat;
    heat.add_heat(6, 3, T0, {48, 27}, {{"person", {{-1, 1.0}, {48 * 27, 1.0}, {7, 0.5}}}});
    json items = heat.take(std::nullopt, true);
    REQUIRE(items.size() == 1);
    CHECK(items[0]["heat"]["cells"]["person"] == json{{"7", 0.5}});
    // a damaged spool item (bad cell key) is restored without the bad cell, not thrown
    heat.restore(json::array({{{"rule_id", 6}, {"camera_id", 3}, {"bucket_start", "2025-10-09T08:53:00Z"},
                               {"in_count", 0}, {"out_count", 0}, {"max_count", 0}, {"avg_count", 0}, {"samples", 0},
                               {"heat", {{"grid", {48, 27}}, {"cells", {{"person", {{"x", 1.0}, {"3", 2.0}}}}}}}}}));
    items = heat.take(std::nullopt, true);
    REQUIRE(items.size() == 1);
    CHECK(items[0]["heat"]["cells"]["person"] == json{{"3", 2.0}});
}

TEST_CASE("speed: a track that inherited an entry but was never inside does not throw (C3)") {
    json road = json::array({{0.0, 0.3}, {1.0, 0.3}, {1.0, 0.7}, {0.0, 0.7}});
    auto r = mkr<SpeedZone>("speed", {{"polygon", road}, {"distance_m", 20}});
    // car 1 inside, lost; car 2 appears right there but already outside the zone (its predecessor's entry carried over)
    run_frames(*r, {{person(1, 0.5, 0.65, 0.2, 0.16, 0.9, false, "car")}});
    CHECK_NOTHROW(run_frames(*r, rep({person(2, 0.5, 0.72, 0.2, 0.16, 0.9, false, "car")}, 10), 10, T0 + 200));
    CHECK(!r->enter.contains({"car", 2}));
}

TEST_CASE("events: scene events (no object) are the overview image in person_crop mode (C3)") {
    std::string dir = tmpdir();
    class OneSnap : public IEngine {
    public:
        explicit OneSnap(std::string p) : path(std::move(p)) {}
        std::string path;
        void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
        std::set<std::string> camera_ids() override { return {}; }
        bool send(const json&) override { return true; }
        std::optional<Message> request(const json&, double) override { return std::nullopt; }
        void send_snap(const std::string&, const std::string&) override {}
        std::optional<Snap> wait_snap(const std::string& req, double) override {
            write_file(path, jpeg_encode(Image(640, 360, {90, 90, 90}), 90));
            Snap s;
            s.req = req;
            s.ok = true;
            s.path = path;
            s.ts = T0;
            return s;
        }
        void discard_snap(const std::string&) override {}
        std::vector<std::string> loaded() override { return {}; }
        std::map<std::string, std::string> failed() override { return {}; }
        bool running() override { return true; }
        int restarts() override { return 0; }
    } eng(dir + "/s.jpg");
    Signal stop;
    EventPipeline pipe(dir + "/spool", &eng, [](const std::string&) { return json(); }, nullptr, stop);
    pipe.set_image_mode("person_crop", 480);
    auto sa = mkr<StaffAbsent>("staff_absent", {{"polygon", full()}, {"absent_s", 1}});
    auto ev = run_frames(*sa, rep({}, 20));
    REQUIRE(ev.size() == 1);
    CHECK(!ev[0].bbox);
    std::string path = pipe.build(ev[0], "ev-1");
    std::string text, jpg;
    REQUIRE(read_file(path, text));
    CHECK(json::parse(text)["details"]["image"]["src"] == "overview");
    REQUIRE(read_file(path.substr(0, path.size() - 5) + ".jpg", jpg));
    Image img;
    REQUIRE(jpeg_decode(jpg, img));
    CHECK(img.w == 640);  // the whole (annotated) frame
    CHECK(pipe.metrics()["images"]["overview"] == 1);
    rm_rf(dir);
}
