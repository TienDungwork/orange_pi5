// Ports of the non-face, non-plate tests of runner/tests/test_rules.py (C2 rule types).
#include "helpers.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>


using namespace t;

using Counts = std::map<std::string, long long>;

static Counts rc2_counts(long long a, long long b) { return Counts{{"a_to_b", a}, {"b_to_a", b}}; }

// person(track, x, y, w, h, conf, held, cls) with the class first
static Obj rc2_p(int track, const std::string& cls, double x = 0.5, double y = 0.5, double w = 0.05, double h = 0.2,
                 double conf = 0.9) {
    return person(track, x, y, w, h, conf, false, cls);
}

static std::vector<Frame> rc2_cat(std::vector<Frame> a, const std::vector<Frame>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static json rc2_hline(double y) { return json::array({json::array({0, y}), json::array({1, y})}); }

static json rc2_dict_line() {
    return json::array({json{{"x", 0.0}, {"y", 0.5}}, json{{"x", 1.0}, {"y", 0.5}}});
}

static long long rc2_sum(const Counts& c) {
    long long s = 0;
    for (const auto& kv : c) s += kv.second;
    return s;
}

// ------------------------------------------------------------------ catalog defaults / registry
TEST_CASE("event_type_from_api_and_catalog_defaults (c2)") {
    Intrusion r(json{{"id", 1}, {"camera_id", 3}, {"type", "intrusion"}, {"event_type", "intrusion_v2"},
                     {"config", json::object()}},
                nullptr);
    CHECK(r.event_type == "intrusion_v2");
    CHECK(r.dwell_s == 1.0);
    CHECK(mkr<LineCross>("line_cross", json::object())->severity == "info");
    CHECK(mkr<LineCross>("line_cross", json::object())->cooldown_s == 5);
    CHECK(mkr<FireSmoke>("fire_smoke", json::object())->cooldown_s == 60);
    CHECK(mkr<IllegalParking>("illegal_parking", json::object())->dwell_s == 300);
    CHECK(mkr<PlateRecognition>("plate_recognition", json::object())->alert_on == "all");  // 2026-10-23 product default (Python: blacklist)
}

TEST_CASE("registry builds every type (c2)") {
    CHECK(rule_types().size() == 23);  // + the aioc vehicle types (direction_line, wrong_way, no_helmet, overload)
    for (const auto& i : rule_types()) {
        auto r = build_rule({{"id", 9}, {"camera_id", 1}, {"type", i.type}, {"config", json::object()}},
                            std::make_shared<RuleContext>());
        INFO(i.type);
        CHECK(r != nullptr);
    }
}

// ------------------------------------------------------------------ intrusion
TEST_CASE("intrusion_fires_once_inside_polygon") {
    auto r = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"confidence", 0.5}});
    auto frames = rc2_cat(rep({person(1, 0.1, 0.5)}, 3), rep({person(1, 0.5, 0.5)}, 20));
    auto ev = run_frames(*r, frames);
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.event_type == "intrusion");
    CHECK(e.track.value_or(-1) == 1);
    CHECK(e.cls.value_or("") == "person");
    CHECK(e.title == "Xâm nhập vùng cấm");
    REQUIRE(e.polygon.has_value());
    CHECK(!e.polygon->empty());
    REQUIRE(e.bbox.has_value());
    CHECK(e.bbox->w > 0);
    CHECK(r->violating.count(TrackKey{"person", 1}) == 1);
}

TEST_CASE("events_false_runs_the_rule_without_events") {
    auto r = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"confidence", 0.5}, {"events", false}});
    auto frames = rc2_cat(rep({person(1, 0.1, 0.5)}, 3), rep({person(1, 0.5, 0.5)}, 20));
    CHECK(run_frames(*r, frames).empty());
    CHECK(r->violating.count(TrackKey{"person", 1}) == 1);  // state still runs (LiveView alert colour)
    auto on = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"confidence", 0.5}, {"events", true}});
    CHECK(run_frames(*on, frames).size() == 1);
}

TEST_CASE("intrusion_ignores_held_low_conf_and_other_classes") {
    auto r = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"confidence", 0.5}});
    Frame f = {person(1, 0.5, 0.5, 0.05, 0.2, 0.9, true), person(2, 0.5, 0.5, 0.05, 0.2, 0.3), rc2_p(3, "car")};
    CHECK(run_frames(*r, rep(f, 10)).empty());
}

TEST_CASE("intrusion_min_duration_and_hysteresis") {
    auto r = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 2}});
    // confidence dips below threshold for a few frames: track stays a candidate (hysteresis)
    std::vector<Frame> frames;
    for (int i = 0; i < 15; ++i) frames.push_back({person(1, 0.5, 0.5, 0.05, 0.2, (i % 4) ? 0.9 : 0.3)});
    CHECK(run_frames(*r, frames).empty());  // 1.4 s < 2 s
    auto ev = run_frames(*r, rep({person(1)}, 10), 10, T0 + 1500);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["dwell_s"].get<double>() >= 2);
}

TEST_CASE("cooldowns") {
    auto r = mkr<Intrusion>("intrusion",
                            {{"polygon", square()}, {"cooldown_s", 5}, {"min_duration_s", 0}, {"notify", true}});
    auto ev = run_frames(*r, rep({person(1), person(2)}, 3));
    // per object: both intruders get their event; the cooldown only spaces out the notifications
    REQUIRE(ev.size() == 2);
    CHECK(ev[0].track.value_or(-1) == 1);
    CHECK(ev[0].notify == true);
    CHECK(ev[1].track.value_or(-1) == 2);
    CHECK(ev[1].notify == false);
    ev = run_frames(*r, {{person(1), person(2)}}, 10, T0 + 6000);
    CHECK(ev.empty());  // still the same stay: reported once (2026-11-20; was: a per-track cooldown of >= 300 s)
    ev = run_frames(*r, {{person(1)}}, 10, T0 + 12000);
    CHECK(ev.empty());
    ev = run_frames(*r, rep(Frame{}, 1), 10, T0 + 30000);  // gone (track state dropped after track_gc_s)
    ev = run_frames(*r, {{person(1)}}, 10, T0 + 40000);
    CHECK(ev.size() == 1);  // a new stay after cooldown_s: a new event
}

TEST_CASE("schedule_gates_rule (c2)") {
    int off_day = (local_time(T0).weekday + 1) % 7;
    auto r = mkr<Intrusion>(
        "intrusion",
        {{"polygon", square()},
         {"schedule", json::array({json{{"days", json::array({off_day})}, {"start", "00:00"}, {"end", "23:59"}}})}});
    CHECK(run_frames(*r, rep({person(1)}, 5)).empty());
}

// ------------------------------------------------------------------ crowd
TEST_CASE("crowd_count") {
    auto r = mkr<CrowdCount>("crowd_count", {{"polygon", square()}, {"max_count", 2}, {"cooldown_s", 30}});
    Frame two;
    for (int i = 0; i < 2; ++i) two.push_back(person(i, 0.3 + 0.1 * i));
    CHECK(run_frames(*r, rep(two, 5)).empty());
    Frame four;
    for (int i = 0; i < 4; ++i) four.push_back(person(i, 0.3 + 0.1 * i));
    four.push_back(person(9, 0.05));
    auto ev = run_frames(*r, rep(four, 5), 10, T0 + 1000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra == json{{"count", 4}, {"max_count", 2}});
    CHECK(ev[0].event_type == "crowd");
    CHECK(!ev[0].track.has_value());
    CHECK(ev[0].bbox.has_value());
    CHECK(r->violating.size() == 4);
    REQUIRE(!r->texts.empty());
    CHECK(r->texts[0].find("4/2") != std::string::npos);
}

// ------------------------------------------------------------------ line cross
TEST_CASE("line_cross_direction_and_counts") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_dict_line()}, {"direction", "a_to_b"}, {"cooldown_s", 0},
                                           {"track_cooldown_s", 0}});
    std::vector<Frame> down, up;
    for (int i = 0; i < 10; ++i) down.push_back({person(1, 0.5, 0.3 + 0.05 * i)});  // top -> bottom = a_to_b
    for (int i = 0; i < 10; ++i) up.push_back({person(2, 0.5, 0.8 - 0.05 * i)});    // bottom -> top = b_to_a
    auto ev = run_frames(*r, down);
    auto ev2 = run_frames(*r, up, 10, T0 + 2000);
    ev.insert(ev.end(), ev2.begin(), ev2.end());
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].track.value_or(-1) == 1);
    CHECK(ev[0].extra["direction"] == "a_to_b");
    CHECK(r->counts == rc2_counts(1, 1));
    CHECK(ev[0].line.has_value());
}

TEST_CASE("line_cross_both_and_on_line_point") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}});
    auto frames = rc2_cat(rc2_cat(rep({person(1, 0.5, 0.45)}, 2), rep({person(1, 0.5, 0.5)}, 1)),
                          rep({person(1, 0.5, 0.55)}, 2));
    CHECK(run_frames(*r, frames).size() == 1);  // stopping exactly on the line still counts once
}

TEST_CASE("line_cross_ignores_jitter_around_the_line") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}});
    auto frames = rep({person(1, 0.5, 0.45)}, 3);
    for (int i = 0; i < 40; ++i) frames.push_back({person(1, 0.5, 0.5 + ((i % 2) ? 0.01 : -0.01))});
    CHECK(run_frames(*r, frames).empty());
    CHECK(r->counts == rc2_counts(0, 0));
}

TEST_CASE("line_cross_needs_settled_side_and_no_immediate_bounce") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}, {"track_cooldown_s", 0}});
    // one frame on the other side is not enough (settle 2 frames)
    auto f1 = rc2_cat(rc2_cat(rep({person(1, 0.5, 0.4)}, 2), rep({person(1, 0.5, 0.6)}, 1)), rep({person(1, 0.5, 0.4)}, 2));
    CHECK(run_frames(*r, f1).empty());
    // crossing then going straight back is two crossings: in and out (2026-11-20; the bounce back used to be dropped
    // while the track was re-armed on the old side, so a person dithering on the line counted "in" again and again)
    auto r2 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}, {"track_cooldown_s", 0}});
    auto f2 = rc2_cat(rc2_cat(rep({person(2, 0.5, 0.4)}, 2), rep({person(2, 0.5, 0.6)}, 2)), rep({person(2, 0.5, 0.4)}, 2));
    auto ev = run_frames(*r2, f2);
    CHECK(ev.size() == 2);
    CHECK(r2->counts == rc2_counts(1, 1));
}

TEST_CASE("line_cross_fires_two_frames_after_a_slow_walker_crosses") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}, {"track_cooldown_s", 0}});
    std::vector<double> ys;
    for (int i = 0; i < 20; ++i) ys.push_back(0.47 + 0.004 * i);  // 0.47 -> 0.546
    std::optional<int> hit;
    for (int i = 0; i < 20; ++i)
        if (!run_frames(*r, {{person(1, 0.5, ys[i])}}, 10, T0 + i * 66).empty()) hit = i;
    // settled (2 frames past trigger_margin) and clearly over (hysteresis 0.015): the first frame >= 0.515
    std::optional<int> first_clear;
    for (int i = 0; i < 20; ++i)
        if (ys[i] - 0.5 >= 0.015 - 1e-9) {
            first_clear = i;
            break;
        }
    REQUIRE(first_clear.has_value());
    REQUIRE(hit.has_value());
    CHECK(*hit == *first_clear);
    CHECK(r->counts == rc2_counts(1, 0));
}

TEST_CASE("line_cross_standing_on_the_line_counts_once") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}, {"track_cooldown_s", 0},
                                           {"rebounce_s", 0}});
    auto frames = rep({person(1, 0.5, 0.45)}, 3);
    for (int i = 0; i < 60; ++i) frames.push_back({person(1, 0.5, 0.5 + (((i / 3) % 2) ? 0.008 : -0.008))});
    run_frames(*r, frames);
    CHECK(rc2_sum(r->counts) <= 1);
}

TEST_CASE("line_cross_uses_the_unsmoothed_box_centre") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.5)}, {"cooldown_s", 0}, {"track_cooldown_s", 0}});
    auto o = [](double fy) {
        Obj p = person(1, 0.5, 0.3);  // displayed box stays above the line (smoothing lag)
        p.cx = 0.5;
        p.cy = fy;
        return Frame{p};
    };
    auto ev = run_frames(*r, rc2_cat(rep(o(0.45), 2), rep(o(0.52), 2)));
    CHECK(ev.size() == 1);
}

TEST_CASE("zone_and_line_use_the_box_centre_not_the_feet") {
    json zone = json::array({json::array({0, 0.6}), json::array({1, 0.6}), json::array({1, 1}), json::array({0, 1})});
    Obj feet_in = obj_at(0.45, 0.3, 0.1, 0.4, "person", 0.9, 1);  // centre y 0.5, feet y 0.7
    CHECK(run_frames(*mkr<Intrusion>("intrusion", {{"polygon", zone}}), rep({feet_in}, 30)).empty());
    Obj centre_in = obj_at(0.45, 0.5, 0.1, 0.4, "person", 0.9, 2);  // centre y 0.7
    CHECK(run_frames(*mkr<Intrusion>("intrusion", {{"polygon", zone}}), rep({centre_in}, 30)).size() == 1);
    auto lc = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", rc2_hline(0.6)}, {"cooldown_s", 0}, {"track_cooldown_s", 0}});
    std::optional<int> hit;
    for (int i = 0; i < 30; ++i) {
        Frame f = {obj_at(0.45, 0.2 + 0.02 * i, 0.1, 0.4, "person", 0.9, 3)};
        if (!run_frames(*lc, {f}, 10, T0 + i * 100).empty()) {
            hit = i;
            break;
        }
    }
    REQUIRE(hit.has_value());
    double c = 0.2 + 0.02 * *hit + 0.2;
    CHECK(0.6 < c);  // fired when the centre (not the feet) was just past the line
    CHECK(c < 0.66);
}

// ------------------------------------------------------------------ loitering
TEST_CASE("loitering_with_brief_exit") {
    auto r = mkr<Loitering>("loitering", {{"polygon", square()}, {"dwell_s", 3}});
    auto frames = rc2_cat(rc2_cat(rep({person(1)}, 20), rep({person(1, 0.1)}, 3)), rep({person(1)}, 15));
    auto ev = run_frames(*r, frames);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].event_type == "loitering");
    CHECK(ev[0].extra["dwell_s"].get<double>() >= 3);
}

TEST_CASE("loitering_resets_after_leaving") {
    auto r = mkr<Loitering>("loitering", {{"polygon", square()}, {"dwell_s", 3}});
    auto frames = rc2_cat(rc2_cat(rep({person(1)}, 20), rep({person(1, 0.1)}, 60)), rep({person(1)}, 20));
    CHECK(run_frames(*r, frames).empty());
}

// ------------------------------------------------------------------ vehicles
TEST_CASE("vehicle_detect_classes") {
    // vehicle_det (R1): car (incl. buses / trucks) + motorbike; an old config's "truck" is read as car (C3)
    auto r = mkr<VehicleDetect>("vehicle_detect", {{"polygon", square()}, {"classes", json::array({"car", "truck"})}});
    CHECK(r->classes == std::set<std::string>{"car"});
    auto ev = run_frames(*r, {{rc2_p(1, "motorbike"), rc2_p(2, "car", 0.5, 0.5, 0.2, 0.15)}});
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].cls.value_or("") == "car");
    CHECK(ev[0].event_type == "vehicle");
    CHECK(ev[0].extra["vehicle_class"] == "car");
    auto req = r->required_caps();
    CHECK(std::set<std::string>(req.begin(), req.end()) == std::set<std::string>{"detect:car"});
    auto def = mkr<VehicleDetect>("vehicle_detect", {{"polygon", square()}});
    CHECK(def->classes == std::set<std::string>{"car", "motorbike"});
}

TEST_CASE("illegal_parking_stationary") {
    auto r = mkr<IllegalParking>("illegal_parking", {{"polygon", square()}, {"dwell_s", 5}, {"max_move", 0.03}});
    std::vector<Frame> moving;
    for (int i = 0; i < 10; ++i) moving.push_back({rc2_p(7, "car", 0.3 + 0.02 * i, 0.5, 0.2, 0.15)});
    CHECK(run_frames(*r, moving).empty());
    auto parked = rep({rc2_p(7, "car", 0.5, 0.5, 0.2, 0.15)}, 60);
    auto ev = run_frames(*r, parked, 10, T0 + 1000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].event_type == "illegal_parking");
    CHECK(ev[0].extra["dwell_s"].get<double>() >= 5);
}

// ------------------------------------------------------------------ fire / smoke
TEST_CASE("fire_smoke_detections_within_window") {
    auto r = mkr<FireSmoke>("fire_smoke", {{"min_frames", 3}, {"confidence", 0.5}, {"window_s", 3}});
    Obj f = rc2_p(1, "fire", 0.5, 0.5, 0.05, 0.2, 0.8);
    Obj s = rc2_p(2, "smoke", 0.5, 0.5, 0.05, 0.2, 0.8);
    // isolated detections further apart than the window never add up
    std::vector<Frame> iso;
    iso.push_back({f});
    iso = rc2_cat(iso, rep({}, 39));
    iso.push_back({f});
    iso = rc2_cat(iso, rep({}, 39));
    iso.push_back({f});
    CHECK(run_frames(*r, iso, 10).empty());
    // the detector runs at 2 fps on a 10 fps camera: one frame in five has boxes -> 3 hits within 1 s
    std::vector<Frame> burst;
    for (int k = 0; k < 3; ++k) {
        burst.push_back({f, s});
        burst = rc2_cat(burst, rep({}, 4));
    }
    auto ev = run_frames(*r, burst, 10, T0 + 20000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].event_type == "fire_smoke");
    CHECK(ev[0].severity == "critical");
    CHECK(ev[0].cls.value_or("") == "fire");
    CHECK(ev[0].title == "Phát hiện cháy");
    CHECK(ev[0].extra["kinds"] == json::array({"fire", "smoke"}));
    CHECK(ev[0].extra["frames"] == 3);
    CHECK(r->required_caps() == std::vector<std::string>{"detect:fire", "detect:smoke"});
}

// ------------------------------------------------------------------ zone not drawn
TEST_CASE("intrusion_without_zone_is_idle_until_drawn") {
    auto r = mkr<Intrusion>("intrusion", {{"confidence", 0.5}, {"min_duration_s", 0}});  // zone not drawn yet
    CHECK(run_frames(*r, rep({person(1)}, 20)).empty());
    CHECK(r->violating.empty());
    auto r2 = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"confidence", 0.5}, {"min_duration_s", 0}});
    CHECK(run_frames(*r2, rep({person(1)}, 20)).size() == 1);
}
