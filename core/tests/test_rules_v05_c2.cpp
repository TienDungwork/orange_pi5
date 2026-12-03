// Ports of the non-face tests of runner/tests/test_rules_v05.py: line_cross per class + wrong way, crowd sustain,
// staff_absent, zone functions idle until a zone is drawn.
#include "helpers.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "api.hpp"

using namespace t;

using Counts = std::map<std::string, long long>;

static json v05c2_line() { return json::array({json{{"x", 0.0}, {"y", 0.5}}, json{{"x", 1.0}, {"y", 0.5}}}); }

static Counts v05c2_counts(long long a, long long b) { return Counts{{"a_to_b", a}, {"b_to_a", b}}; }

static std::vector<Frame> v05c2_walk(int track, bool down = true, const std::string& cls = "person", int n = 6) {
    std::vector<double> ys;
    for (int i = 0; i < n; ++i) ys.push_back(0.3 + 0.08 * i);
    if (!down) std::reverse(ys.begin(), ys.end());
    std::vector<Frame> out;
    for (double y : ys) out.push_back({person(track, 0.5, y, 0.05, 0.2, 0.9, false, cls)});
    return out;
}

// ------------------------------------------------------------------ registry / requires
TEST_CASE("registry_and_requires (c2)") {
    std::set<std::string> types;
    for (const auto& i : rule_types()) types.insert(i.type);
    CHECK(types.count("staff_absent") == 1);
    CHECK(types.count("face_attendance") == 1);
    CHECK(types.count("unauthorized_person") == 1);
    CHECK(rule_requires({{"type", "staff_absent"}, {"config", json::object()}}) == std::vector<std::string>{"detect:person"});
    CHECK(rule_requires({{"type", "line_cross"}, {"config", {{"classes", json::array({"car", "motorbike"})}}}}) ==
          std::vector<std::string>{"detect:car", "detect:motorbike"});
    CHECK(rule_requires({{"type", "line_cross"}, {"config", json::object()}}) == std::vector<std::string>{"detect:person"});
}

// ------------------------------------------------------------------ line_cross
TEST_CASE("line_cross_vehicle_classes_counted_per_class") {
    auto store = std::make_shared<CounterStore>();
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", v05c2_line()},
                                           // a config saved before vehicle_det: truck is read as car (C3)
                                           {"classes", json::array({"car", "motorbike", "truck"})},
                                           {"cooldown_s", 0},
                                           {"track_cooldown_s", 0},
                                           {"rebounce_s", 0}});
    r->counters = store;
    long long t = T0;
    const std::vector<std::pair<std::string, bool>> walks = {
        {"car", true}, {"car", true}, {"motorbike", false}, {"person", true}, {"car", false}};
    for (size_t k = 0; k < walks.size(); ++k) {
        run_frames(*r, v05c2_walk(10 + static_cast<int>(k), walks[k].second, walks[k].first), 10, t);
        t += 1000;
    }
    CHECK(r->counts == v05c2_counts(2, 2));  // the person is not one of the classes
    CHECK(r->classes == std::set<std::string>{"car", "motorbike"});
    CHECK(r->class_counts == std::map<std::string, Counts>{{"car", v05c2_counts(2, 1)},
                                                           {"motorbike", v05c2_counts(0, 1)}});
    json items = store->take(std::nullopt, true);
    std::map<std::string, std::pair<long long, long long>> by_class;
    long long in_sum = 0, out_sum = 0;
    for (const json& it : items) {
        REQUIRE(it.contains("by_class"));
        for (auto c = it["by_class"].begin(); c != it["by_class"].end(); ++c) {
            auto& agg = by_class[c.key()];
            agg.first += c.value()["in"].get<long long>();
            agg.second += c.value()["out"].get<long long>();
        }
        in_sum += it["in_count"].get<long long>();
        out_sum += it["out_count"].get<long long>();
    }
    CHECK(by_class == std::map<std::string, std::pair<long long, long long>>{
                          {"car", {2, 1}}, {"motorbike", {0, 1}}});
    CHECK(in_sum == 2);
    CHECK(out_sum == 2);
}

TEST_CASE("counter_store_by_class_restore_roundtrip") {
    std::vector<json> sink;
    CounterStore store("", [](const json&) { throw ApiError("down", 503); });
    store.add_cross(7, 3, T0, "a_to_b", "car");
    store.add_cross(7, 3, T0, "b_to_a", "car");
    CHECK(store.flush(std::nullopt, true) == false);  // kept in memory
    store.send = [&sink](const json& items) {
        for (const json& i : items) sink.push_back(i);
    };
    store.add_cross(7, 3, T0, "a_to_b", "bus");
    CHECK(store.flush(std::nullopt, true));
    REQUIRE(sink.size() == 1);
    CHECK(sink[0]["by_class"] == json{{"bus", {{"in", 1}, {"out", 0}}}, {"car", {{"in", 1}, {"out", 1}}}});
}

TEST_CASE("line_cross_wrong_way") {
    auto r = mkr<LineCross>("line_cross", {{"line", v05c2_line()},  // count only: wrong way still alerts
                                           {"direction", "a_to_b"},
                                           {"wrong_way", true},
                                           {"classes", json::array({"car"})},
                                           {"cooldown_s", 0},
                                           {"track_cooldown_s", 0}});
    auto ok = run_frames(*r, v05c2_walk(1, true, "car"));  // allowed direction: counted, no event
    auto bad = run_frames(*r, v05c2_walk(2, false, "car"), 10, T0 + 2000);
    CHECK(ok.empty());
    REQUIRE(bad.size() == 1);
    Event& e = bad[0];
    CHECK(e.title == "Đi ngược chiều");
    CHECK(e.severity == "warning");
    CHECK(e.event_type == "line_cross");
    CHECK(e.extra["wrong_way"] == true);
    CHECK(e.extra["direction"] == "b_to_a");
    CHECK(e.extra["allowed_direction"] == "a_to_b");
    CHECK(e.extra["object_class"] == "car");
    CHECK(r->counts == v05c2_counts(1, 1));
    // wrong_way with direction "both" is meaningless: behaves like a normal line
    auto r2 = mkr<LineCross>("line_cross",
                             {{"create_events", true}, {"line", v05c2_line()}, {"wrong_way", true}, {"cooldown_s", 0},
                              {"track_cooldown_s", 0}});
    CHECK(!r2->wrong_way);
    CHECK(run_frames(*r2, v05c2_walk(3, true)).size() == 1);
}

// ------------------------------------------------------------------ crowd sustain ("tụ tập")
TEST_CASE("crowd_sustain") {
    auto r = mkr<CrowdCount>("crowd_count", {{"polygon", full()}, {"max_count", 2}, {"sustain_s", 3}});
    Frame crowd;
    for (int i = 0; i < 4; ++i) crowd.push_back(person(i, 0.2 + 0.1 * i));
    Frame two(crowd.begin(), crowd.begin() + 2);
    CHECK(run_frames(*r, rep(crowd, 25)).empty());                // 2.4 s
    CHECK(run_frames(*r, rep(two, 3), 10, T0 + 2500).empty());    // a 0.3 s dip (missed detections) ...
    auto ev = run_frames(*r, rep(crowd, 3), 10, T0 + 2800);       // ... does not restart the sustain timer
    CHECK(ev.size() == 1);
    r = mkr<CrowdCount>("crowd_count", {{"polygon", full()}, {"max_count", 2}, {"sustain_s", 3}});
    CHECK(run_frames(*r, rep(crowd, 25)).empty());
    CHECK(run_frames(*r, rep(two, 30), 10, T0 + 2500).empty());   // dispersed for 3 s: timer reset
    CHECK(run_frames(*r, rep(crowd, 25), 10, T0 + 5500).empty());
    ev = run_frames(*r, rep(crowd, 10), 10, T0 + 8000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title.rfind("Tụ tập đông người", 0) == 0);
    CHECK(ev[0].extra["count"] == 4);
    CHECK(ev[0].extra["sustain_s"].get<double>() >= 3);
    CHECK(mkr<CrowdCount>("crowd_count", {{"min_duration_s", 4}})->min_duration_s == 4);  // legacy key still honoured
}

// ------------------------------------------------------------------ staff_absent
TEST_CASE("staff_absent_and_return") {
    auto r = mkr<StaffAbsent>("staff_absent",
                              {{"polygon", square()}, {"min_people", 1}, {"absent_s", 10}, {"present_s", 3}});
    Frame there = {person(1)};
    CHECK(run_frames(*r, rep(there, 20)).empty());
    REQUIRE(!r->texts.empty());
    CHECK(r->texts[0].find("Có mặt 1/1") != std::string::npos);
    // gone 8 s, someone walks through for 1 s (not "present" long enough), still gone -> absent after 10 s total
    CHECK(run_frames(*r, rep({}, 80), 10, T0 + 2000).empty());
    CHECK(run_frames(*r, rep(there, 10), 10, T0 + 10000).empty());
    auto ev = run_frames(*r, rep({}, 30), 10, T0 + 11000);
    REQUIRE(ev.size() == 1);
    Event& e = ev[0];
    CHECK(e.event_type == "staff_absent");
    CHECK(e.extra["status"] == "absent");
    CHECK(e.extra["absent_s"].get<double>() >= 10);
    REQUIRE(e.polygon.has_value());
    CHECK(!e.polygon->empty());
    CHECK(!e.track.has_value());
    CHECK(e.severity == "warning");
    REQUIRE(!r->texts.empty());
    CHECK(r->texts[0].find("Vắng") != std::string::npos);
    CHECK(run_frames(*r, rep({}, 100), 10, T0 + 15000).empty());  // one event per absence
    auto back = run_frames(*r, rep(there, 40), 10, T0 + 30000);
    REQUIRE(back.size() == 1);
    CHECK(back[0].extra["status"] == "returned");
    CHECK(back[0].severity == "info");
    double absent = back[0].extra["absent_s"].get<double>();
    CHECK(25 <= absent);
    CHECK(absent <= 30);
    CHECK(r->alerted == false);
    CHECK(!r->absent_since.has_value());
}

TEST_CASE("staff_absent_min_people_and_no_return_event") {
    auto r = mkr<StaffAbsent>("staff_absent", {{"polygon", full()},
                                               {"min_people", 2},
                                               {"absent_s", 2},
                                               {"present_s", 0},
                                               {"report_return", false}});
    auto ev = run_frames(*r, rep({person(1)}, 30));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["min_people"] == 2);
    CHECK(ev[0].extra["count"] == 1);
    CHECK(run_frames(*r, rep({person(1), person(2, 0.3)}, 5), 10, T0 + 4000).empty());
    CHECK(r->alerted == false);
}

TEST_CASE("staff_absent_schedule_restarts_timer") {
    int off_day = (local_time(T0).weekday + 1) % 7;
    auto r = mkr<StaffAbsent>(
        "staff_absent",
        {{"absent_s", 1},
         {"schedule", json::array({json{{"days", json::array({off_day})}, {"start", "00:00"}, {"end", "23:59"}}})}});
    CHECK(run_frames(*r, rep({}, 30)).empty());
}

// ------------------------------------------------------------------ zone functions idle until drawn
template <class R>
static void v05c2_idle(const char* type, const std::vector<Frame>& frames, bool expect_events) {
    INFO(type);
    json cfg = {{"max_count", 1}, {"dwell_s", 0}, {"absent_s", 1}, {"min_duration_s", 0}, {"cooldown_s", 0}};
    auto r = mkr<R>(type, cfg);
    CHECK(r->info.zone_required);
    CHECK(run_frames(*r, frames).empty());
    CHECK(r->violating.empty());
    CHECK(r->texts.empty());
    json cfg2 = {{"polygon", full()}, {"max_count", 1}, {"dwell_s", 1}, {"absent_s", 1}, {"min_duration_s", 0},
                 {"cooldown_s", 0}};
    auto r2 = mkr<R>(type, cfg2);
    auto ev = run_frames(*r2, frames);
    if (expect_events) CHECK(!ev.empty());
}

TEST_CASE("zone_functions_idle_until_a_zone_is_drawn (c2)") {
    Frame people;
    for (int i = 1; i < 6; ++i) people.push_back(person(i, 0.1 * i));
    auto crowd = rep(people, 60);
    auto cars = rep({person(1, 0.5, 0.5, 0.2, 0.15, 0.9, false, "car")}, 60);
    v05c2_idle<CrowdCount>("crowd_count", crowd, true);
    v05c2_idle<Intrusion>("intrusion", crowd, true);
    v05c2_idle<Loitering>("loitering", crowd, true);
    v05c2_idle<StaffAbsent>("staff_absent", rep({}, 60), true);
    v05c2_idle<VehicleDetect>("vehicle_detect", cars, true);
    v05c2_idle<IllegalParking>("illegal_parking", cars, false);  // Python: `or cls in (..., IllegalParking)`
}
