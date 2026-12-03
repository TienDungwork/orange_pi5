// 2026-10-22 face flow rework (head pipeline, pi6 live test), ports of runner/tests/test_face_f3.py: decisions while
// the head box is held / gone still fire, a recognised person stays recognised, a head track with only unusable faces
// is a stranger when it leaves, every unrecognised track is "Người lạ" on the LiveView.
#include <cmath>

#include "helpers.hpp"
#include "liveview.hpp"

using namespace t;

namespace {
Obj hbox(int track, double conf = 0.9, bool held = false, double x = 0.5) {
    return person(track, x, 0.5, 0.03, 0.06, conf, held, "head");
}
Attr hface(int track, const std::vector<double>& v, long long ts, double q = 0.9) { return face(track, v, ts, q, "head"); }
TrackKey H(int track) { return {"head", track}; }
std::vector<Event> cat(std::vector<Event> a, const std::vector<Event>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
std::vector<std::string> statuses(const std::vector<Event>& ev) {
    std::vector<std::string> out;
    for (const auto& e : ev) out.push_back(py_str(get_or_null(e.extra, "status")));
    return out;
}
}  // namespace

TEST_CASE("f3: known decision while the box is held fires with the last box") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5)}, {hbox(5, 0.9, true)}});
    auto ev = r->attr(hface(5, unit(1), T0), T0 + 1500);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "known");
    CHECK(ev[0].track == 5);
    CHECK(ev[0].bbox.has_value());
}

TEST_CASE("f3: decision after the box is gone fires") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, rep({hbox(5)}, 3));
    run_frames(*r, rep({}, 10), 10, T0 + 300);
    CHECK(statuses(r->attr(hface(5, unit(1), T0 + 200), T0 + 200)) == std::vector<std::string>{"known"});
}

TEST_CASE("f3: decision for a track below the box score fires") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, rep({hbox(5, 0.3)}, 3));  // never a candidate (confidence 0.5)
    run_frames(*r, rep({}, 3), 10, T0 + 300);
    auto ev = r->attr(hface(5, unit(1), T0 + 200), T0 + 200);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["name"] == "Nguyễn Văn A");
}

TEST_CASE("f3: stranger decided while held fires") {
    auto r = mk<FaceRecognition>({{"alert_on", "stranger"}}, 1, ctx_rules());
    run_frames(*r, {{hbox(7)}, {hbox(7, 0.9, true)}});
    CHECK(r->attr(hface(7, unit(51), T0), T0).empty());
    auto ev = r->attr(hface(7, unit(52), T0 + 1000), T0 + 1000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title == "Phát hiện người lạ");
}

TEST_CASE("f3: head single match at similarity decides (pi5: one best face per window)") {
    auto r = mk<FaceRecognition>({{"alert_on", "known"}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5)}});
    auto a = unit(1), b = unit(51);
    double ab = 0;
    for (int i = 0; i < 8; ++i) ab += a[i] * b[i];
    std::vector<double> w(8), v(8);
    double n = 0;
    for (int i = 0; i < 8; ++i) n += (w[i] = b[i] - ab * a[i]) * w[i];
    for (int i = 0; i < 8; ++i) v[i] = 0.55 * a[i] + std::sqrt(1 - 0.55 * 0.55) * w[i] / std::sqrt(n);  // cos 0.55 to A
    auto ev = r->attr(hface(5, v, T0, 0.1), T0);
    REQUIRE(ev.size() == 1);
    double s = ev[0].extra["similarity"].get<double>();
    CHECK(s >= 0.5);
    CHECK(s < 0.6);
}

TEST_CASE("f3: a recognised person stays recognised") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5)}});
    CHECK(r->attr(hface(5, unit(1), T0), T0).size() == 1);
    std::vector<Event> ev;
    for (int i = 0; i < 4; ++i) ev = cat(ev, r->attr(hface(5, unit(51 + i), T0 + 1000 * (i + 1)), T0 + 1000 * (i + 1)));
    CHECK(ev.empty());
    CHECK(r->decided[H(5)]["status"] == "known");
}

TEST_CASE("f3: stranger then recognised: one event per track, the identity is updated") {
    // 2026-11-20: was two events (stranger, then the employee); a blacklisted person still always raises his own
    auto r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5)}});
    auto ev = cat(r->attr(hface(5, unit(51), T0), T0), r->attr(hface(5, unit(52), T0 + 1000), T0 + 1000));
    ev = cat(ev, r->attr(hface(5, unit(1), T0 + 2000), T0 + 2000));
    CHECK(statuses(ev) == std::vector<std::string>{"stranger"});
    CHECK(r->decided[H(5)]["status"] == "known");
}

TEST_CASE("f3: head with only unusable faces is a stranger when it leaves (stranger_exit_s on)") {
    auto r = mk<FaceRecognition>({{"alert_on", "stranger"}, {"stranger_exit_s", 2}}, 1, ctx_rules());
    CHECK(run_frames(*r, rep({hbox(9)}, 20)).empty());  // 2 s in view
    CHECK(r->attr(hface(9, unit(51), T0 + 500, 0.05), T0 + 500).empty());  // low q: does not vote
    CHECK(r->attr(hface(9, unit(52), T0 + 1500, 0.1), T0 + 1500).empty());
    CHECK(r->decided.count(H(9)) == 0);
    CHECK(run_frames(*r, rep({}, 15), 10, T0 + 2000).empty());  // gone 1.5 s
    auto ev = run_frames(*r, rep({}, 10), 10, T0 + 3500);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].title == "Phát hiện người lạ");
    CHECK(ev[0].extra["exit"] == true);
    CHECK(ev[0].extra["faces"] == 2);
    CHECK(ev[0].track == 9);
    CHECK(ev[0].ts == T0 + 1900);  // when it was last seen
    CHECK(run_frames(*r, rep({}, 30), 10, T0 + 5000).empty());  // once
}

TEST_CASE("f3: no exit stranger without faces or for a recognised person") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}, {"stranger_exit_s", 2}}, 1, ctx_rules());
    run_frames(*r, rep({hbox(9), hbox(10, 0.9, false, 0.2)}, 10));
    CHECK(r->attr(hface(10, unit(1), T0 + 500, 0.05), T0 + 500).size() == 1);  // clear match at any quality
    CHECK(run_frames(*r, rep({}, 50), 10, T0 + 1000).empty());  // 9: no face, 10: known
}

TEST_CASE("f3: attendance check-in while held") {
    auto r = mk<FaceAttendance>(json::object(), 1, ctx_rules());
    run_frames(*r, {{hbox(5)}, {hbox(5, 0.9, true)}});
    auto ev = r->attr(hface(5, unit(2), T0), T0 + 200);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["kind"] == "check_in");
}

TEST_CASE("f3: unauthorized decided while held fires") {
    auto r = mk<UnauthorizedPerson>({{"polygon", square()}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5)}, {hbox(5, 0.9, true)}});
    r->attr(hface(5, unit(51), T0), T0);
    auto ev = r->attr(hface(5, unit(52), T0 + 1000), T0 + 1000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["reason"] == "stranger");
}

template <class R>
static void state_dropped_with_track() {
    auto r = mk<R>({{"alert_on", "all"}, {"polygon", square()}}, 1, ctx_rules());  // unauthorized_person needs a zone
    run_frames(*r, {{hbox(5)}});
    r->attr(hface(5, unit(1), T0), T0);
    CHECK(r->decided.count(H(5)) == 1);
    run_frames(*r, rep({}, 3), 10, T0 + 20000);
    CHECK(r->votes.count(H(5)) == 0);
    CHECK(r->best.count(H(5)) == 0);
    CHECK(r->decided.count(H(5)) == 0);
    CHECK(r->qual.count(H(5)) == 0);
    CHECK(r->fired_as.count(H(5)) == 0);
    CHECK(r->vote_t.count(H(5)) == 0);
    CHECK(r->tries.count(H(5)) == 0);
    CHECK(r->last_t.count(H(5)) == 0);
    CHECK(r->seen.count(H(5)) == 0);
    CHECK(r->boxes.count(H(5)) == 0);
}

TEST_CASE("f3: face state is dropped with the track") {
    state_dropped_with_track<FaceRecognition>();
    state_dropped_with_track<FaceAttendance>();
    state_dropped_with_track<UnauthorizedPerson>();
}

TEST_CASE("f3: liveview every unrecognised head is a stranger") {
    std::shared_ptr<FaceRecognition> r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    cr.on_boxes(Boxes{"3", T0, 1920, 1080, {hbox(1), hbox(2, 0.3)}});
    using D = std::pair<std::string, std::optional<std::string>>;
    const D stranger{"Người lạ", IDENTITY_COLORS.at("stranger")};
    CHECK(cr.display(hbox(1)) == stranger);
    CHECK(cr.display(hbox(2, 0.3)) == stranger);
    cr.on_attr(hface(1, unit(2), T0 + 100));
    CHECK(cr.display(hbox(1)) == D{"Trần Thị B · NV02", IDENTITY_COLORS.at("staff")});
    CHECK(cr.display(hbox(2)) == stranger);
}

TEST_CASE("f3: exit stranger is off by default") {
    auto r = mk<FaceRecognition>({{"alert_on", "stranger"}}, 1, ctx_rules());
    CHECK(r->stranger_exit_s == 0.0);
    run_frames(*r, rep({hbox(9)}, 20));
    r->attr(hface(9, unit(51), T0 + 500, 0.05), T0 + 500);
    CHECK(run_frames(*r, rep({}, 60), 10, T0 + 2000).empty());
    CHECK(r->decided.count(H(9)) == 0);
}

TEST_CASE("f3: alert_on known: no stranger event of any kind") {
    auto r = mk<FaceRecognition>({{"alert_on", "known"}, {"stranger_exit_s", 2}}, 1, ctx_rules());
    std::vector<Event> ev = run_frames(*r, rep({hbox(7), hbox(9, 0.9, false, 0.2)}, 10));
    ev = cat(ev, r->attr(hface(7, unit(51), T0 + 100), T0 + 100));
    ev = cat(ev, r->attr(hface(7, unit(52), T0 + 900), T0 + 900));  // decided stranger
    CHECK(r->decided[H(7)]["status"] == "stranger");
    ev = cat(ev, r->attr(hface(9, unit(53), T0 + 500, 0.05), T0 + 500));  // unusable face only
    ev = cat(ev, run_frames(*r, rep({}, 60), 10, T0 + 1000));              // both gone (exit decision for 9)
    CHECK(ev.empty());
    run_frames(*r, {{hbox(5)}}, 10, T0 + 7000);
    CHECK(statuses(r->attr(hface(5, unit(1), T0 + 7000), T0 + 7000)) == std::vector<std::string>{"known"});
}

TEST_CASE("f3: liveview head colours: bad red, good yellow, recognised green") {
    std::shared_ptr<FaceRecognition> r = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    auto g = [](int t, bool good) {
        Obj o = hbox(t);
        o.good = good;
        return o;
    };
    cr.on_boxes(Boxes{"3", T0, 1920, 1080, {g(1, true), g(2, false)}});
    using D = std::pair<std::string, std::optional<std::string>>;
    CHECK(cr.display(g(1, true)) == D{"Người lạ", IDENTITY_COLORS.at("head_good")});
    CHECK(cr.display(g(2, false)) == D{"Người lạ", IDENTITY_COLORS.at("head_bad")});
    CHECK(IDENTITY_COLORS.at("head_good") == "#eab308");
    CHECK(IDENTITY_COLORS.at("head_bad") == "#ef4444");
    cr.on_attr(hface(1, unit(2), T0 + 100));
    const D known{"Trần Thị B · NV02", IDENTITY_COLORS.at("staff")};
    CHECK(cr.display(g(1, true)) == known);
    CHECK(cr.display(g(1, false)) == known);  // recognised wins over a bad head box
    // the payload: alert_on all makes the recognised track violating - its colour stays green, heads red / yellow
    LiveView lv(0.0);
    auto p = lv.build(Boxes{"3", T0 + 200, 1920, 1080, {g(1, false), g(2, true), g(3, false)}}, &cr, 10.0);
    REQUIRE(p);
    std::map<int, std::string> col;
    for (const auto& b : (*p)["bounding_boxes"]) col[b["track_id"].get<int>()] = b["color"].get<std::string>();
    CHECK(col[1] == "#22c55e");
    CHECK(col[2] == "#eab308");
    CHECK(col[3] == "#ef4444");
}

// ------------------------------------------------------------------ zones (2026-10-22: face rule with a polygon)
static Obj gh(int t, double x, bool held = false) {
    Obj o = hbox(t, 0.9, held, x);
    o.good = true;
    return o;
}

TEST_CASE("f3 zone: events only for tracks inside the zone, held / stepped-out cases") {
    auto r = mk<FaceRecognition>({{"alert_on", "known"}, {"polygon", square()}}, 1, ctx_rules());
    // 1: always outside -> recognised (label) but no event
    run_frames(*r, {{gh(1, 0.05)}});
    CHECK(r->attr(hface(1, unit(1), T0), T0).empty());
    CHECK(r->decided[H(1)]["status"] == "known");
    // 2: inside, the box is held when the decision comes -> event with the last (inside) box
    run_frames(*r, {{gh(2, 0.5)}, {gh(2, 0.5, true)}}, 10, T0 + 1000);
    CHECK(r->attr(hface(2, unit(1), T0 + 1000), T0 + 1200).size() == 1);
    // 3: face from inside, stepped out before the window's face arrived -> event (inside at the face's time)
    run_frames(*r, {{gh(3, 0.5)}, {gh(3, 0.05)}, {gh(3, 0.05)}}, 10, T0 + 2000);
    CHECK(r->attr(hface(3, unit(2), T0 + 2000), T0 + 2000).size() == 1);
    // 4: was inside long ago, face from outside -> no event
    run_frames(*r, {{gh(4, 0.5)}}, 10, T0 + 3000);
    run_frames(*r, rep({gh(4, 0.05)}, 20), 10, T0 + 3100);
    CHECK(r->attr(hface(4, unit(2), T0 + 5000), T0 + 5000).empty());
    // 1 walks into the zone later: its event comes then
    CHECK(run_frames(*r, {{gh(1, 0.5)}}, 10, T0 + 6000).size() == 1);
}

TEST_CASE("f3 zone: LiveView publishes only boxes inside a face-rule zone") {
    std::shared_ptr<Rule> zone = mk<FaceRecognition>({{"alert_on", "all"}, {"polygon", square()}}, 1, ctx_rules());
    CameraRules cr("3", {zone});
    CHECK(cr.hidden(gh(1, 0.05)));
    CHECK(!cr.hidden(gh(2, 0.5)));
    LiveView lv(0.0);
    auto p = lv.build(Boxes{"3", T0, 1920, 1080, {gh(1, 0.05), gh(2, 0.5)}}, &cr, 1.0);
    REQUIRE(p);
    REQUIRE((*p)["bounding_boxes"].size() == 1);
    CHECK((*p)["bounding_boxes"][0]["track_id"] == 2);
    // several face rules: the union; one without a polygon = the whole frame
    std::shared_ptr<Rule> other = mk<FaceRecognition>({{"alert_on", "all"}, {"polygon", json::array({{{"x", 0.0}, {"y", 0.0}}, {{"x", 0.1}, {"y", 0.0}}, {{"x", 0.1}, {"y", 1.0}}, {{"x", 0.0}, {"y", 1.0}}})}}, 1, ctx_rules());
    CameraRules two("3", {zone, other});
    CHECK(!two.hidden(gh(1, 0.05)));
    CHECK(two.hidden(gh(3, 0.15)));
    std::shared_ptr<Rule> full = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    CameraRules withfull("3", {zone, full});
    CHECK(!withfull.hidden(gh(1, 0.05)));
    // unauthorized_person without a zone is idle: does not make the frame visible
    std::shared_ptr<Rule> idle = mk<UnauthorizedPerson>(json::object(), 1, ctx_rules());
    CameraRules withidle("3", {zone, idle});
    CHECK(withidle.hidden(gh(1, 0.05)));
    // no face rule: nothing hidden
    CameraRules none("3", {});
    CHECK(!none.hidden(gh(1, 0.05)));
}

TEST_CASE("f3 zone: crop_only lists the face-class tracks inside the zone") {
    std::shared_ptr<Rule> zone = mk<FaceRecognition>({{"alert_on", "all"}, {"polygon", square()}}, 1, ctx_rules());
    CameraRules cr("3", {zone});
    auto co = cr.crop_only({gh(1, 0.05), gh(2, 0.5), person(5, 0.5)});
    REQUIRE(co);
    CHECK((*co)["head"] == std::optional<std::vector<int>>(std::vector<int>{2}));
    CHECK((*co)["person"] == std::optional<std::vector<int>>(std::vector<int>{5}));
    CHECK(co->count("car") == 0);  // no plate rule here
    std::shared_ptr<Rule> full = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    CameraRules f("3", {full});
    auto cf = f.crop_only({gh(1, 0.05)});
    REQUIRE(cf);
    CHECK(!(*cf)["head"].has_value());  // whole frame
}
