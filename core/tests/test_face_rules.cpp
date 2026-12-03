// Ports of the face tests of runner/tests/test_rules.py, test_rules_v05.py, test_high_v09.py, test_medium_v09.py.
#include <set>

#include "helpers.hpp"

using namespace t;

static std::vector<int> tracks_of(const std::vector<Event>& ev) {
    std::vector<int> out;
    for (const auto& e : ev) out.push_back(e.track.value_or(-1));
    return out;
}

static std::vector<std::string> titles(const std::vector<Event>& ev) {
    std::vector<std::string> out;
    for (const auto& e : ev) out.push_back(e.title);
    return out;
}

static std::vector<std::string> extra_of(const std::vector<Event>& ev, const char* k) {
    std::vector<std::string> out;
    for (const auto& e : ev) out.push_back(py_str(get_or_null(e.extra, k)));
    return out;
}

// ------------------------------------------------------------------ test_rules.py
TEST_CASE("event_type_from_api_and_catalog_defaults (face)") {
    CHECK(mk<FaceRecognition>(json::object())->similarity == 0.5);
    auto r = std::make_unique<FaceRecognition>(
        json{{"id", 1}, {"camera_id", 3}, {"type", "face_recognition"}, {"event_type", "face_v2"}, {"config", json::object()}},
        nullptr);
    CHECK(r->event_type == "face_v2");
    CHECK(mk<FaceRecognition>(json::object())->event_type == "face");
}

TEST_CASE("registry_has_all_types") {
    std::set<std::string> types;
    for (const auto& i : rule_types()) types.insert(i.type);
    CHECK(types == std::set<std::string>{"intrusion", "crowd_count", "line_cross", "loitering", "vehicle_detect",
                                         "illegal_parking", "face_recognition", "plate_recognition", "fire_smoke",
                                         "staff_absent", "face_attendance", "unauthorized_person", "vehicle_access",
                                         "speed", "parking_occupancy", "queue", "person_down", "tailgating", "heatmap",
                                         "direction_line", "wrong_way", "no_helmet", "overload_passenger"});
    CHECK(build_rule({{"id", 9}, {"camera_id", 1}, {"type", "nope"}, {"config", json::object()}},
                     std::make_shared<RuleContext>()) == nullptr);
    CHECK(build_rule({{"id", 9}, {"camera_id", 1}, {"type", "face_attendance"}, {"config", json::object()}},
                     std::make_shared<RuleContext>()) != nullptr);
}

TEST_CASE("face_known_vote_and_label") {
    auto r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 3}}, 1, ctx_rules());
    run_frames(*r, {{person(4)}});
    auto noisy = add(unit(3), unit(99), 0.05);
    std::vector<Event> ev;
    for (int i = 0; i < 3; ++i) {
        auto e = r->attr(face(4, noisy, T0 + 100 * i), T0 + 100 * i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.event_type == "face");
    CHECK(e.extra["status"] == "known");
    CHECK(e.extra["employee_id"] == 12);
    CHECK(e.extra["name"] == "Trần Thị B");
    CHECK(e.label == std::optional<std::string>("Trần Thị B"));
    CHECK(e.extra["similarity"].get<double>() > 0.6);
    std::shared_ptr<Rule> sr(std::move(r));
    CameraRules cr("3", {sr});
    CHECK(cr.label_for(person(4)) == "Trần Thị B");
}

TEST_CASE("face_stranger_alert_and_known_ignored") {
    auto r = mk<FaceRecognition>({{"min_stranger_votes", 3}, {"min_stranger_span_s", 0}, {"similarity", 0.6},
                                  {"alert_on", "stranger"}, {"min_votes", 2}},
                                 1, ctx_rules());
    run_frames(*r, {{person(1), person(2)}});
    std::vector<Event> ev;
    for (int i = 0; i < 3; ++i) {
        auto a = r->attr(face(1, unit(51 + i)), T0 + i);  // unknown faces (seed 50 is 0.76 from employee B)
        ev.insert(ev.end(), a.begin(), a.end());
        auto b = r->attr(face(2, unit(1)), T0 + i);  // employee A
        ev.insert(ev.end(), b.begin(), b.end());
    }
    CHECK(tracks_of(ev) == std::vector<int>{1});
    CHECK(ev[0].extra["status"] == "stranger");
    CHECK(ev[0].title == "Phát hiện người lạ");
    CHECK(r->labels[P(2)] == "Nguyễn Văn A");
}

TEST_CASE("face_polygon_gates_until_inside") {
    auto r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "all"}, {"min_votes", 1}, {"polygon", square()}}, 1,
                                 ctx_rules());
    run_frames(*r, {{person(1, 0.05)}});
    CHECK(r->attr(face(1, unit(1)), T0).empty());  // decided but outside the zone
    auto ev = run_frames(*r, {{person(1, 0.5)}}, 10, T0 + 500);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "known");
}

TEST_CASE("face_fast_known_single_clear_vote_and_votes_survive_low_box_scores") {
    auto r = mk<FaceRecognition>({{"similarity", 0.5}, {"alert_on", "known"}, {"min_votes", 3}}, 1, ctx_rules());
    run_frames(*r, {{person(4)}});
    // one clear frontal face (q 0.9) close to employee A: decided at once
    auto ev = r->attr(face(4, add(unit(1), unit(98), 0.1), T0 + 100), T0 + 100);
    CHECK(r->decided[P(4)]["employee_id"] == 11);
    CHECK(ev.size() == 1);
    // a low-quality vote alone does not decide
    auto r2 = mk<FaceRecognition>({{"similarity", 0.5}, {"alert_on", "known"}, {"min_votes", 3}}, 1, ctx_rules());
    run_frames(*r2, {{person(5)}});
    r2->attr(face(5, unit(1), T0, 0.35), T0);
    CHECK(r2->decided.count(P(5)) == 0);
    // 12 s of frames with a low box score: the vote is kept (refreshed by the face vote), a 2nd vote decides
    run_frames(*r2, rep({person(5, 0.5, 0.5, 0.05, 0.2, 0.2)}, 120), 10, T0 + 100);
    r2->attr(face(5, unit(1), T0 + 12200, 0.35), T0 + 12200);
    CHECK(r2->decided[P(5)]["employee_id"] == 11);
}

TEST_CASE("face_low_quality_votes_only_as_strong_known_match") {
    auto r = mk<FaceRecognition>({{"similarity", 0.5}, {"alert_on", "all"}, {"min_votes", 3}}, 1, ctx_rules());
    run_frames(*r, {{person(6), person(7)}});
    // profile faces (q 0) of employee A, similarity ~1 >= 0.5 + 0.1: they vote, two agreeing votes decide
    r->attr(face(6, unit(1), T0, 0.0), T0);
    r->attr(face(6, add(unit(1), unit(97), 0.05), T0 + 100, 0.0), T0 + 100);
    CHECK(r->decided[P(6)]["employee_id"] == 11);
    // profile faces matching nobody never vote "stranger"
    for (int i = 0; i < 5; ++i) r->attr(face(7, unit(60 + i), T0 + i, 0.0), T0 + i);
    CHECK(r->decided.count(P(7)) == 0);
    CHECK((r->votes.count(P(7)) == 0 || r->votes[P(7)].empty()));
}

TEST_CASE("face_identity_kept_while_box_present_at_low_score") {
    std::shared_ptr<FaceRecognition> r =
        mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 2}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    run_frames(*r, {{person(1)}});
    cr.on_attr(face(1, unit(1), T0));
    CHECK(cr.known_tracks() == std::vector<int>{1});
    run_frames(*r, rep({person(1, 0.5, 0.5, 0.05, 0.2, 0.1)}, 150), 10, T0 + 100);  // 15 s bent down
    CHECK(cr.known_tracks() == std::vector<int>{1});
    CHECK(r->decided[P(1)]["employee_id"] == 11);
    run_frames(*r, rep({}, 120), 10, T0 + 20000);  // really gone: forgotten after track_gc_s
    CHECK(cr.known_tracks().empty());
}

// ------------------------------------------------------------------ test_rules_v05.py
TEST_CASE("registry_and_requires") {
    std::vector<std::string> facereq = {"detect:head|detect:person", "face:detect", "face:embed"};
    for (const char* t : {"face_attendance", "unauthorized_person", "face_recognition"})
        CHECK(rule_requires({{"type", t}, {"config", json::object()}}) == facereq);
    CHECK(rule_requires({{"type", "staff_absent"}, {"config", json::object()}}) == std::vector<std::string>{"detect:person"});
    CHECK(rule_requires({{"type", "line_cross"}, {"config", {{"classes", {"car", "motorbike"}}}}}) ==
          std::vector<std::string>{"detect:car", "detect:motorbike"});
    CHECK(rule_requires({{"type", "line_cross"}, {"config", json::object()}}) == std::vector<std::string>{"detect:person"});
}

TEST_CASE("face_recognition_watchlist") {
    auto r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "stranger"}, {"min_votes", 2}}, 1, ctx_v05());
    run_frames(*r, {{person(1), person(2, 0.3), person(3, 0.7)}});
    CHECK(vote(*r, 1, unit(1)).empty());  // staff, alert_on stranger
    auto ev = vote(*r, 2, unit(4));      // blacklist ALWAYS alerts
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].severity == "critical");
    CHECK(ev[0].title == "Danh sách đen: Đối tượng D");
    CHECK(ev[0].extra["category"] == "blacklist");
    CHECK(ev[0].crop);
    CHECK(vote(*r, 3, unit(3)).empty());  // vip not alerted with alert_on=stranger
    auto rv = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "vip"}, {"min_votes", 2}}, 1, ctx_v05());
    run_frames(*rv, {{person(1), person(3, 0.7)}});
    CHECK(vote(*rv, 1, unit(1)).empty());
    ev = vote(*rv, 3, unit(3));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].severity == "info");
    CHECK(ev[0].title == "Khách VIP: Khách C");
    auto rk = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "blacklist"}, {"min_votes", 2}}, 1, ctx_v05());
    run_frames(*rk, {{person(1), person(2, 0.3)}});
    CHECK(vote(*rk, 1, unit(1)).empty());
    CHECK(vote(*rk, 2, unit(4)).size() == 1);
}

TEST_CASE("face_attendance_checkin_once_per_day_and_checkout") {
    std::string dir = tmpdir();
    auto store = std::make_shared<AttendanceStore>(dir);
    auto r = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 2}, {"mode", "both"}}, 1, ctx_v05());
    r->attendance = store;
    run_frames(*r, {{person(1)}});
    auto ev = vote(*r, 1, unit(1));
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.event_type == "attendance");
    CHECK(e.title == "Điểm danh vào: Nguyễn Văn A");
    CHECK(e.crop);
    CHECK(e.extra["kind"] == "check_in");
    CHECK(e.extra["employee_id"] == 11);
    std::string key = "11|" + local_day(T0);
    auto rec = [&] { return store->records_copy()[key]; };
    // one clear vote at high similarity decides at once (fast path): the check-in is the first vote
    CHECK(rec()["first_seen"] == T0);
    CHECK(rec()["counts"] == json{{"3", 1}});
    CHECK(rec()["first_event_id"] == "r1-cam3-t1-" + std::to_string(T0));
    // still visible later: check-out time follows (every touch_every_s), no new count
    run_frames(*r, rep({person(1)}, 3), 10, T0 + 60000);
    CHECK(rec()["last_seen"].get<long long>() >= T0 + 60000);
    CHECK(rec()["counts"] == json{{"3", 1}});
    // same employee on a new track later today: counted, no second check-in event
    run_frames(*r, {{person(5)}}, 10, T0 + 120000);
    CHECK(vote(*r, 5, unit(1), 3, T0 + 120000).empty());
    CHECK(rec()["counts"] == json{{"3", 2}});
    CHECK(rec()["first_seen"] == T0);
    // vip ignored; blacklist -> critical event, not recorded
    run_frames(*r, {{person(7), person(8, 0.3)}}, 10, T0 + 130000);
    CHECK(vote(*r, 7, unit(3), 3, T0 + 130000).empty());
    auto bl = vote(*r, 8, unit(4), 3, T0 + 130000);
    REQUIRE(bl.size() == 1);
    CHECK(bl[0].severity == "critical");
    CHECK(bl[0].extra["kind"] == "blacklist");
    CHECK(store->records_copy().size() == 1);
    rm_rf(dir);
}

TEST_CASE("face_attendance_modes_and_polygon") {
    auto store = std::make_shared<AttendanceStore>();
    auto out = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 1}, {"mode", "check_out"}, {"sighting_event", false}}, 2,
                                  ctx_v05());
    out->attendance = store;
    run_frames(*out, {{person(1)}});
    CHECK(vote(*out, 1, unit(2), 1).empty());  // check-out camera: never a check-in event
    std::string key = "12|" + local_day(T0);
    auto rec = [&] { return store->records_copy()[key]; };
    CHECK(rec()["first_seen"].is_null());
    CHECK(rec()["last_seen"] == T0);
    auto inn = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 1}, {"mode", "check_in"}, {"polygon", square()},
                                   {"checkin_event", true}, {"sighting_event", false}},
                                  3, ctx_v05());
    inn->camera_id = "4";
    inn->attendance = store;
    run_frames(*inn, {{person(9, 0.05)}}, 10, T0 + 1000);
    CHECK(vote(*inn, 9, unit(2), 1, T0 + 1000).empty());  // outside the zone: wait
    auto ev = run_frames(*inn, {{person(9, 0.5)}}, 10, T0 + 2000);
    CHECK(ev.size() == 1);
    CHECK(rec()["first_seen"] == T0 + 2000);
    CHECK(rec()["first_camera_id"] == 4);
    CHECK(rec()["last_camera_id"] == 3);
    CHECK(rec()["counts"] == json{{"3", 1}, {"4", 1}});
    auto quiet = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 1}, {"checkin_event", false}, {"sighting_event", false}},
                                    4, ctx_v05());
    run_frames(*quiet, {{person(1)}});
    CHECK(vote(*quiet, 1, unit(1), 1).empty());
    CHECK(quiet->attendance->checked_in(11, T0));
}

TEST_CASE("unauthorized_person") {
    json cfg = {{"similarity", 0.6}, {"min_votes", 2}, {"polygon", square()}, {"allowed_departments", {"Kho"}},
                {"unknown_timeout_s", 3}, {"cooldown_s", 0}, {"min_stranger_votes", 2}, {"min_stranger_span_s", 0}};
    auto r = mk<UnauthorizedPerson>(cfg, 1, ctx_v05());
    run_frames(*r, {{person(1, 0.3), person(2, 0.4), person(3, 0.5), person(4, 0.6), person(5, 0.7), person(6, 0.05)}});
    CHECK(vote(*r, 1, unit(1)).empty());  // Kho: allowed
    auto ev = vote(*r, 2, unit(2));      // Kế toán: not allowed
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["reason"] == "not_allowed");
    CHECK(ev[0].event_type == "unauthorized");
    CHECK(ev[0].title == "Không được phép vào vùng: Trần Thị B");
    CHECK(ev[0].crop);
    CHECK(vote(*r, 3, unit(3)).empty());  // vip allowed (allow_vip default)
    auto bl = vote(*r, 4, unit(4));
    REQUIRE(bl.size() == 1);
    CHECK(bl[0].severity == "critical");
    CHECK(bl[0].extra["reason"] == "blacklist");
    auto st = vote(*r, 5, unit(77));
    REQUIRE(st.size() == 1);
    CHECK(st[0].extra["reason"] == "stranger");
    CHECK(st[0].title == "Người lạ vào vùng cấm");
    CHECK(vote(*r, 6, unit(78)).empty());              // stranger outside the zone
    CHECK(vote(*r, 2, unit(2), 3, T0 + 10).empty());  // one event per track
    // no face decision for 3 s inside the zone -> "unknown"
    auto unk = run_frames(*r, rep({person(9, 0.5)}, 40), 10, T0 + 1000);
    REQUIRE(unk.size() == 1);
    CHECK(unk[0].extra["reason"] == "unknown");
    CHECK(unk[0].extra["dwell_s"].get<double>() >= 3);
    json cfg2 = cfg;
    cfg2["alert_unknown"] = false;
    auto r2 = mk<UnauthorizedPerson>(cfg2, 1, ctx_v05());
    CHECK(run_frames(*r2, rep({person(9, 0.5)}, 60)).empty());
}

TEST_CASE("unauthorized_allowed_ids_and_empty_lists") {
    auto r = mk<UnauthorizedPerson>({{"polygon", full()}, {"similarity", 0.6}, {"min_votes", 1}, {"allowed_employees", {12}},
                                     {"cooldown_s", 0}},
                                    1, ctx_v05());
    run_frames(*r, {{person(1), person(2, 0.3)}});
    CHECK(vote(*r, 2, unit(2), 1).empty());
    CHECK(vote(*r, 1, unit(1), 1).size() == 1);
    auto everyone = mk<UnauthorizedPerson>({{"polygon", full()}, {"similarity", 0.6}, {"min_votes", 1}, {"allow_vip", false}}, 1,
                                           ctx_v05());
    run_frames(*everyone, {{person(1), person(3, 0.3)}});
    CHECK(vote(*everyone, 1, unit(1), 1).empty());     // empty lists: every registered person allowed ...
    CHECK(vote(*everyone, 3, unit(3), 1).size() == 1);  // ... except VIPs when allow_vip is off
}

TEST_CASE("face_attendance_sighting_events_with_cooldown") {
    std::string dir = tmpdir();
    auto store = std::make_shared<AttendanceStore>(dir);
    auto r = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 2}, {"sighting_cooldown_min", 10}}, 1, ctx_v05());
    r->attendance = store;
    run_frames(*r, {{person(1)}});
    CHECK(extra_of(vote(*r, 1, unit(1)), "kind") == std::vector<std::string>{"check_in"});
    // same person, new track 2 minutes later: inside the 10 min cooldown -> no event
    run_frames(*r, {{person(2)}}, 10, T0 + 120000);
    CHECK(vote(*r, 2, unit(1), 3, T0 + 120000).empty());
    // 11 minutes after the check-in: a sighting event
    run_frames(*r, {{person(3)}}, 10, T0 + 660000);
    auto ev = vote(*r, 3, unit(1), 3, T0 + 660000);
    CHECK(extra_of(ev, "kind") == std::vector<std::string>{"sighting"});
    CHECK(ev[0].title == "Nhận diện: Nguyễn Văn A");
    CHECK(ev[0].crop);
    // a second camera's rule has its own cooldown; already checked in today -> sighting right away
    auto r2 = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 2}}, 7, ctx_v05());
    r2->camera_id = "9";
    r2->attendance = store;
    run_frames(*r2, {{person(4)}}, 10, T0 + 700000);
    CHECK(extra_of(vote(*r2, 4, unit(1), 3, T0 + 700000), "kind") == std::vector<std::string>{"sighting"});
    // sighting_event off -> only the daily check-in
    auto r3 = mk<FaceAttendance>({{"similarity", 0.6}, {"min_votes", 2}, {"sighting_event", false}}, 8, ctx_v05());
    r3->attendance = store;
    run_frames(*r3, {{person(5)}}, 10, T0 + 800000);
    CHECK(vote(*r3, 5, unit(1), 3, T0 + 800000).empty());
    rm_rf(dir);
}

TEST_CASE("zone_functions_idle_until_a_zone_is_drawn (unauthorized_person)") {
    Frame crowd;
    for (int i = 1; i <= 5; ++i) crowd.push_back(person(i, 0.1 * i));
    json cfg = {{"max_count", 1}, {"dwell_s", 0}, {"absent_s", 1}, {"min_duration_s", 0}, {"cooldown_s", 0}};
    auto r = mk<UnauthorizedPerson>(cfg);
    CHECK(r->info.zone_required);
    CHECK(run_frames(*r, rep(crowd, 60)).empty());
    CHECK(r->violating.empty());
    CHECK(r->texts.empty());
}

// ------------------------------------------------------------------ test_high_v09.py / test_medium_v09.py
static std::shared_ptr<RuleContext> blacklist_ctx() {
    auto c = std::make_shared<RuleContext>();
    c->employees.push_back(
        {{"id", 21}, {"name", "Đối tượng X"}, {"code", "BL1"}, {"category", "blacklist"}, {"embeddings", {unit(5)}}});
    return c;
}

TEST_CASE("face_stranger_then_blacklist_raises_the_critical_event") {
    auto r = mk<FaceRecognition>({{"min_stranger_votes", 3}, {"min_stranger_span_s", 0}, {"similarity", 0.6},
                                  {"alert_on", "stranger"}, {"min_votes", 3}, {"notify", true}},
                                 1, blacklist_ctx());
    run_frames(*r, {{person(4)}});
    std::vector<Event> ev;
    for (int i = 0; i < 3; ++i) {  // far away: votes say stranger
        auto e = r->attr(face(4, unit(70 + i), T0 + i), T0 + i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    CHECK(titles(ev) == std::vector<std::string>{"Phát hiện người lạ"});
    for (int i = 0; i < 15; ++i) {  // closer: clearly the blacklisted person
        auto e = r->attr(face(4, unit(5), T0 + 100 + i), T0 + 100 + i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    REQUIRE(ev.size() == 2);
    CHECK(ev[1].severity == "critical");
    CHECK(ev[1].notify);
    CHECK(starts_with(ev[1].title, "Danh sách đen"));
}

TEST_CASE("face_cooldown_does_not_block_another_persons_event") {
    auto r = mk<FaceRecognition>({{"min_stranger_votes", 3}, {"min_stranger_span_s", 0}, {"similarity", 0.6},
                                  {"alert_on", "stranger"}, {"min_votes", 3}},
                                 1, blacklist_ctx());
    run_frames(*r, {{person(4), person(5, 0.2)}});
    std::vector<Event> ev;
    for (int i = 0; i < 3; ++i) {
        auto a = r->attr(face(4, unit(70 + i), T0 + i), T0 + i);
        ev.insert(ev.end(), a.begin(), a.end());
        auto b = r->attr(face(5, unit(80 + i), T0 + i), T0 + i);
        ev.insert(ev.end(), b.begin(), b.end());
    }
    auto tr = tracks_of(ev);
    std::sort(tr.begin(), tr.end());
    CHECK(tr == std::vector<int>{4, 5});
}

TEST_CASE("unauthorized_unknown_then_decided_gets_its_event") {
    auto r = mk<UnauthorizedPerson>({{"polygon", square()}, {"similarity", 0.6}, {"unknown_timeout_s", 2}}, 1, blacklist_ctx());
    auto ev = run_frames(*r, rep({person(7)}, 25));  // 2.5 s inside, no face yet
    CHECK(extra_of(ev, "reason") == std::vector<std::string>{"unknown"});
    for (int i = 0; i < 15; ++i) {
        auto e = r->attr(face(7, unit(5), T0 + 3000 + i), T0 + 3000 + i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    CHECK(extra_of(ev, "reason") == std::vector<std::string>{"unknown", "blacklist"});
    CHECK(ev[1].severity == "critical");
}

TEST_CASE("decided_strangers_are_rechecked_every_few_seconds_not_continuously") {
    std::shared_ptr<FaceRecognition> r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "stranger"}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    cr.on_boxes(Boxes{"3", T0, 1920, 1080, {person(4)}});
    for (int i = 0; i < 8; ++i) cr.on_attr(face(4, unit(60 + i), T0 + 200 * i));
    CHECK(r->decided[P(4)]["status"] == "stranger");
    cr.on_boxes(Boxes{"3", T0 + 1500, 1920, 1080, {person(4)}});
    CHECK(cr.known_tracks() == std::vector<int>{4});  // paused right after its last vote
    cr.on_boxes(Boxes{"3", T0 + 1400 + 1100, 1920, 1080, {person(4)}});
    CHECK(cr.known_tracks().empty());  // re-check window
}

TEST_CASE("head_pipeline_one_clear_vote_decides_at_any_quality_stranger_needs_two") {
    auto r = mk<FaceRecognition>({{"similarity", 0.5}, {"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, {{head(4), head(5, 0.2)}});
    auto ev = r->attr(face(4, unit(3), T0, 0.1, "head"), T0);  // head crop, low q, sim 1.0: decided on 1 vote
    CHECK(ev.size() == 1);
    CHECK(r->decided[TrackKey{"head", 4}]["status"] == "known");
    auto s = [&](int i) { return face(5, unit(80 + i), T0 + i, 0.9, "head"); };
    CHECK(r->attr(s(0), T0).empty());
    CHECK(r->decided.count(TrackKey{"head", 5}) == 0);
    CHECK(r->attr(s(1), T0 + 1000).size() == 1);
    CHECK(r->decided[TrackKey{"head", 5}]["status"] == "stranger");
}

TEST_CASE("stranger_needs_five_votes_over_a_second") {
    auto r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "stranger"}}, 1, ctx_rules());
    run_frames(*r, {{person(4)}});
    std::vector<Event> ev;
    for (int i = 0; i < 4; ++i) {  // 4 far-away faces in 0.3 s: not enough for a stranger
        auto e = r->attr(face(4, unit(60 + i)), T0 + 100 * i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    CHECK(ev.empty());
    CHECK(r->decided.count(P(4)) == 0);
    for (int i = 4; i < 12; ++i) {
        auto e = r->attr(face(4, unit(60 + i)), T0 + 100 * i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    CHECK(titles(ev) == std::vector<std::string>{"Phát hiện người lạ"});
}

static long long at(int y, int mo, int d, int h, int mi) {
    struct tm tm {};
    tm.tm_year = y - 1900;
    tm.tm_mon = mo - 1;
    tm.tm_mday = d;
    tm.tm_hour = h;
    tm.tm_min = mi;
    tm.tm_isdst = -1;
    return static_cast<long long>(mktime(&tm)) * 1000;
}

TEST_CASE("schedule") {
    Schedule s(json::array({{{"days", {0, 1, 2, 3, 4}}, {"start", "08:00"}, {"end", "17:30"}}}));
    CHECK(s.active(at(2026, 10, 12, 9, 0)));  // Monday
    CHECK(!s.active(at(2026, 10, 12, 18, 0)));
    CHECK(!s.active(at(2026, 10, 18, 9, 0)));  // Sunday (6)
    Schedule night(json::array({{{"days", {4}}, {"start", "22:00"}, {"end", "06:00"}}}));
    CHECK(night.active(at(2026, 10, 16, 23, 0)));  // Friday night
    CHECK(night.active(at(2026, 10, 17, 5, 0)));   // Saturday early morning
    CHECK(!night.active(at(2026, 10, 17, 23, 0)));
    CHECK(Schedule(json::array()).active(at(2026, 1, 1, 0, 0)));
}

TEST_CASE("schedule_gates_rule (face_recognition)") {
    time_t sec = static_cast<time_t>(T0 / 1000);
    struct tm tm {};
    localtime_r(&sec, &tm);
    int off_day = ((tm.tm_wday + 6) % 7 + 1) % 7;
    auto r = mk<FaceRecognition>({{"alert_on", "all"}, {"min_votes", 1}, {"similarity", 0.6},
                                  {"schedule", {{{"days", {off_day}}, {"start", "00:00"}, {"end", "23:59"}}}}},
                                 1, ctx_rules());
    CHECK(run_frames(*r, rep({person(1)}, 5)).empty());
    CHECK(r->attr(face(1, unit(1)), T0).empty());
}
