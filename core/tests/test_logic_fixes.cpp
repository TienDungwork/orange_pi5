// 2026-11-20 rule-logic fixes from the deterministic-track audit (perfect tracks through the real rules): line
// crossings that drifted / were lost, the per-object cooldown floor, crowd inheritance of "already reported", the plate
// vote, tailgating order, vehicle_access overstay / bounce, the face stranger upgrade, illegal_parking timing and the
// person_crop event images of scene / vehicle events.
#include <cmath>

#include "events.hpp"
#include "helpers.hpp"
#include "image.hpp"

using namespace t;

namespace {

json lf_hline(double y) { return json::array({json::array({0, y}), json::array({1, y})}); }

Obj lf_car(int track, double x, double y, const std::string& cls = "car") { return person(track, x, y, 0.16, 0.13, 0.9, false, cls); }

std::vector<Frame> lf_walk(int track, double y0, double y1, int n, double x = 0.5, const std::string& cls = "person") {
    std::vector<Frame> out;
    for (int i = 0; i < n; ++i) {
        double y = y0 + (y1 - y0) * i / std::max(1, n - 1);
        out.push_back({cls == "person" ? person(track, x, y) : lf_car(track, x, y, cls)});
    }
    return out;
}

std::vector<Frame> lf_cat(std::vector<Frame> a, const std::vector<Frame>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

std::pair<long long, long long> lf_io(const LineCross& r) { return {r.counts.at("a_to_b"), r.counts.at("b_to_a")}; }

std::vector<std::string> lf_kinds(const std::vector<Event>& ev) {
    std::vector<std::string> out;
    for (const auto& e : ev) out.push_back(py_str(get_or_null(e.extra, "event")));
    return out;
}

}  // namespace

// ------------------------------------------------------------------ 1. line crossings alternate (net stays right)
TEST_CASE("line_cross: dithering over the line keeps in - out = 1 (was in 6 / out 0)") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    std::vector<Frame> f = lf_walk(1, 0.2, 0.47, 10);  // clearly on A
    for (int i = 0; i < 100; ++i) f.push_back({person(1, 0.5, 0.5 + 0.03 * std::sin(2 * M_PI * i / 10.0))});  // 1 s period
    f = lf_cat(f, lf_walk(1, 0.55, 0.8, 10));
    run_frames(*r, f);
    auto [in, out] = lf_io(*r);
    CHECK(in - out == 1);
    CHECK(in <= 11);
    // stepping over and straight back: one in, one out
    auto r2 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    run_frames(*r2, lf_cat(lf_walk(2, 0.3, 0.6, 6), lf_walk(2, 0.6, 0.3, 6)));
    CHECK(lf_io(*r2) == std::make_pair(1LL, 1LL));
    // swaying within the hysteresis band (no clear step over) never counts
    auto r3 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    std::vector<Frame> g = lf_walk(3, 0.3, 0.47, 5);
    for (int i = 0; i < 80; ++i) g.push_back({person(3, 0.5, 0.5 + ((i / 4) % 2 ? 0.012 : -0.012))});
    run_frames(*r3, g);
    CHECK(lf_io(*r3) == std::make_pair(0LL, 0LL));
}

TEST_CASE("line_cross: stopped just past the line counts after confirm_s; lost just past it after cross_lost_s") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    run_frames(*r, lf_cat(lf_walk(1, 0.3, 0.46, 5), rep({person(1, 0.5, 0.51)}, 15)));  // 1 % over, standing
    CHECK(lf_io(*r) == std::make_pair(1LL, 0LL));
    auto r2 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    auto ev = run_frames(*r2, lf_cat(lf_cat(lf_walk(2, 0.4, 0.48, 3), {{person(2, 0.5, 0.51)}, {person(2, 0.5, 0.52)}}),
                                     rep(Frame{}, 10)));  // then out of view
    CHECK(lf_io(*r2) == std::make_pair(1LL, 0LL));
    CHECK(ev.size() == 1);
}

// ------------------------------------------------------------------ 2. ID switch / new track in the band
TEST_CASE("line_cross: an ID switch at the line is counted once; a track appearing in the band counts") {
    auto r = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    run_frames(*r, lf_cat(lf_walk(1, 0.2, 0.49, 10), lf_walk(2, 0.51, 0.8, 10)));
    CHECK(lf_io(*r) == std::make_pair(1LL, 0LL));  // was 0: the new track had no side
    auto r2 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    run_frames(*r2, lf_cat(lf_walk(3, 0.2, 0.62, 10), lf_walk(4, 0.62, 0.8, 10)));
    CHECK(lf_io(*r2) == std::make_pair(1LL, 0LL));  // switch after the crossing: not twice
    auto r3 = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 0}});
    run_frames(*r3, lf_walk(5, 0.49, 0.8, 10));  // appears 1 % above the line (inside the 1.5 % band)
    CHECK(lf_io(*r3) == std::make_pair(1LL, 0LL));
}

// ------------------------------------------------------------------ 3. per-object cooldown = cooldown_s, once per stay
TEST_CASE("cooldown: a re-crossing / re-entry after cooldown_s gets an event; staying gets one event") {
    auto lc = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}});  // cooldown_s 5
    auto ev = run_frames(*lc, lf_walk(1, 0.3, 0.7, 10));
    auto back_ev = run_frames(*lc, lf_walk(1, 0.7, 0.3, 10), 10, T0 + 20000);
    CHECK(ev.size() + back_ev.size() == 2);  // was 1 (per-track cooldown of 300 s)
    auto in = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 1}});  // cooldown_s 30
    auto stay = run_frames(*in, rep({person(1)}, 800), 2);  // 400 s inside
    CHECK(stay.size() == 1);  // was 2 (again after 300 s)
    auto away = run_frames(*in, rep({person(1, 0.05, 0.05)}, 20), 2, T0 + 400000);  // out of the zone 10 s
    auto back = run_frames(*in, rep({person(1)}, 10), 2, T0 + 420000);
    CHECK(away.empty());
    CHECK(back.size() == 1);  // a new stay
    auto pd = mkr<PersonDown>("person_down", {{"min_down_s", 3}});
    auto fall = run_frames(*pd, lf_cat(rep({person(1, 0.5, 0.6, 0.05, 0.3)}, 10), rep({person(1, 0.5, 0.7, 0.2, 0.15)}, 800)), 2);
    CHECK(fall.size() == 1);  // lying 400 s: once (was again after 300 s)
    // counts are never held back by the cooldown
    auto c = mkr<LineCross>("line_cross", {{"create_events", true}, {"line", lf_hline(0.5)}, {"cooldown_s", 30}});
    std::vector<Frame> six;
    for (int i = 0; i < 10; ++i) {
        Frame fr;
        for (int k = 0; k < 6; ++k) fr.push_back(person(10 + k, 0.1 + 0.15 * k, 0.3 + 0.045 * i));
        six.push_back(fr);
    }
    CHECK(run_frames(*c, six).size() == 6);
    CHECK(lf_io(*c) == std::make_pair(6LL, 0LL));
}

// ------------------------------------------------------------------ create_events (web / API option)
TEST_CASE("line_cross create_events: missing / false counts only, true an event per crossing, wrong way always") {
    auto walk2 = lf_cat(lf_walk(1, 0.3, 0.7, 10), lf_walk(2, 0.7, 0.3, 10, 0.3));
    auto off = mkr<LineCross>("line_cross", {{"line", lf_hline(0.5)}});  // key missing
    CHECK(run_frames(*off, walk2).empty());
    CHECK(lf_io(*off) == std::make_pair(1LL, 1LL));  // counted as before
    CHECK(off->counters->today(off->id, T0) == std::make_pair(1LL, 1LL));
    auto no = mkr<LineCross>("line_cross", {{"line", lf_hline(0.5)}, {"create_events", false}});
    CHECK(run_frames(*no, walk2).empty());
    auto on = mkr<LineCross>("line_cross", {{"line", lf_hline(0.5)}, {"create_events", true}});
    CHECK(run_frames(*on, walk2).size() == 2);
    auto ww = mkr<LineCross>("line_cross", {{"line", lf_hline(0.5)}, {"direction", "a_to_b"}, {"wrong_way", true}});
    auto ev = run_frames(*ww, walk2);
    REQUIRE(ev.size() == 1);  // only the wrong-way crossing, without create_events
    CHECK(ev[0].extra["wrong_way"] == true);
    CHECK(lf_io(*ww) == std::make_pair(1LL, 1LL));
}

// ------------------------------------------------------------------ 5. crowd: "already reported" is not inherited
TEST_CASE("intrusion: another person stepping out where one was lost gets his own event; an ID switch does not") {
    auto r = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 1}});
    auto ev = run_frames(*r, rep({person(1, 0.5, 0.5, 0.05, 0.2)}, 20));
    REQUIRE(ev.size() == 1);
    // lost; 0.3 s later a bigger person (another one) right there: dwell carried over, but not the event
    auto e2 = run_frames(*r, rep({person(2, 0.5, 0.56, 0.07, 0.28)}, 5), 10, T0 + 2200);
    CHECK(e2.size() == 1);
    // the same box re-tracked under a new id: not reported again
    auto r2 = mkr<Intrusion>("intrusion", {{"polygon", square()}, {"min_duration_s", 1}});
    run_frames(*r2, rep({person(3)}, 20));
    CHECK(run_frames(*r2, rep({person(4)}, 20), 10, T0 + 2200).empty());
}

// ------------------------------------------------------------------ 4 / 1. vehicle_access
TEST_CASE("vehicle_access: overstay respects alert_on; a car nosing over the line and backing out stays outside") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates.push_back({{"plate", "51F67890"}, {"list", "black"}});
    auto rb = mkr<VehicleAccess>("vehicle_access", {{"line", lf_hline(0.5)}, {"alert_on", "blacklist"}, {"max_stay_h", 0.001}},
                                 1, ctx);
    rb->attr(plate_attr(1, "29B11111"), T0);
    rb->attr(plate_attr(2, "51F67890"), T0);
    std::vector<Frame> f;
    for (int i = 0; i < 10; ++i) f.push_back({lf_car(1, 0.3, 0.3 + 0.04 * i), lf_car(2, 0.7, 0.3 + 0.04 * i)});
    auto ev = run_frames(*rb, lf_cat(f, rep(Frame{}, 300)));
    std::vector<std::string> got;
    for (const auto& e : ev) got.push_back(py_str(get_or_null(e.extra, "event")) + " " + py_str(get_or_null(e.extra, "plate")));
    CHECK(got == std::vector<std::string>{"in 51F67890", "overstay 51F67890"});  // the unknown plate: no overstay
    // decided plate: in, then out 1 s later; nothing left inside, no overstay
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", lf_hline(0.5)}, {"max_stay_h", 0.001}});
    r->attr(plate_attr(3, "36B77777"), T0);
    ev = run_frames(*r, lf_cat(lf_cat(lf_walk(3, 0.3, 0.62, 8, 0.5, "car"), lf_walk(3, 0.62, 0.3, 8, 0.5, "car")),
                               rep(Frame{}, 300)));
    CHECK(lf_kinds(ev) == std::vector<std::string>{"in", "out"});
    REQUIRE(r->inside.has_value());
    CHECK(r->inside->size() == 0);
    // no plate read yet: the pass is cancelled (no event), the counters keep both crossings
    auto r2 = mkr<VehicleAccess>("vehicle_access", {{"line", lf_hline(0.5)}});
    ev = run_frames(*r2, lf_cat(lf_cat(lf_walk(4, 0.3, 0.62, 8, 0.5, "car"), lf_walk(4, 0.62, 0.3, 8, 0.5, "car")),
                                rep(Frame{}, 150)));
    CHECK(ev.empty());
    CHECK(r2->counters->today(r2->id, T0) == std::make_pair(1LL, 1LL));
}

// ------------------------------------------------------------------ 6. plate vote
TEST_CASE("plate_recognition: the plate read right many times wins over a sharper wrong read; a clear read decides at once") {
    auto r = mkr<PlateRecognition>("plate_recognition", json::object());
    std::vector<Event> ev;
    auto add = [&](const std::vector<Event>& e) { ev.insert(ev.end(), e.begin(), e.end()); };
    const char* reads[] = {"30A12345", "30A12346", "30A12345", "30A12345", "30A12346", "30A12345", "30A12345",
                           "30A12346", "30A12345"};
    for (int i = 0; i < 9; ++i) {
        long long ts = T0 + i * 200;
        add(run_frames(*r, {{lf_car(1, 0.5, 0.5)}}, 10, ts));
        bool right = std::string(reads[i]) == "30A12345";
        add(r->attr(plate_attr(1, reads[i], right ? 0.60 : 0.65, "car", ts, right ? 1000 : 1200), ts));
    }
    add(run_frames(*r, rep(Frame{}, 30), 10, T0 + 2000));  // gone: decided on the vote
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "30A12345");  // was 30A12346 (the single best read)
    CHECK(ev[0].extra["votes"] == 6);
    auto r2 = mkr<PlateRecognition>("plate_recognition", json::object());
    run_frames(*r2, {{lf_car(2, 0.5, 0.5)}});
    r2->attr(plate_attr(2, "51F67890"), T0 + 50);  // conf .9, 2000 px: early
    CHECK(r2->decided.contains({"car", 2}));
}

// ------------------------------------------------------------------ 7. tailgating order
TEST_CASE("tailgating: a stranger crossing ahead of the employee is not a follower") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->employees.push_back({{"id", 11}, {"name", "A"}, {"code", "NV01"}, {"embeddings", {unit(1)}}});
    auto r = mkr<Tailgating>("tailgating", {{"line", json::array({json::array({0, 0.5}), json::array({1, 0.5})})},
                                            {"window_s", 3}, {"decide_wait_s", 2}}, 1, ctx);
    r->attr(face(1, unit(1), T0), T0);
    std::vector<Frame> frames;  // the stranger (2) is ahead, the employee (1) behind
    for (int i = 0; i < 12; ++i) frames.push_back({person(1, 0.5, 0.25 + 0.04 * i), person(2, 0.6, 0.3 + 0.04 * i)});
    CHECK(run_frames(*r, lf_cat(frames, rep(Frame{}, 60))).empty());
}

// ------------------------------------------------------------------ minor: face upgrade, illegal_parking timing
TEST_CASE("face_recognition: a stranger recognised later on the same track is not reported twice") {
    auto r = mk<FaceRecognition>({{"min_stranger_votes", 3}, {"min_stranger_span_s", 0}, {"similarity", 0.6},
                                  {"alert_on", "all"}, {"min_votes", 3}},
                                 1, ctx_rules());
    run_frames(*r, {{person(4)}});
    std::vector<Event> ev;
    for (int i = 0; i < 3; ++i) {
        auto e = r->attr(face(4, unit(51 + i), T0 + i), T0 + i);  // matching nobody
        ev.insert(ev.end(), e.begin(), e.end());
    }
    for (int i = 0; i < 10; ++i) {
        auto e = r->attr(face(4, unit(1), T0 + 100 + i), T0 + 100 + i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "stranger");
    CHECK(r->decided[P(4)]["status"] == "known");  // the identity itself is updated (LiveView label)
}

TEST_CASE("illegal_parking: the stationary time starts when the car stops, not ~0.5 s before") {
    auto r = mkr<IllegalParking>("illegal_parking", {{"polygon", square()}, {"dwell_s", 10}});
    std::vector<Frame> f;
    for (int i = 0; i <= 30; ++i) f.push_back({lf_car(1, 0.5, 0.25 + 0.01 * i)});  // 0.1 / s, stops at 3.0 s (y .55)
    auto ev = run_frames(*r, lf_cat(f, rep({lf_car(1, 0.5, 0.55)}, 150)));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].ts >= T0 + 12900);  // 10 s after it stopped (was ~12.4 s)
    CHECK(ev[0].ts <= T0 + 13100);
}

// ------------------------------------------------------------------ 9. person_crop images of scene / vehicle events
namespace {

class LfSnap : public IEngine {
public:
    explicit LfSnap(std::string p, long long ts) : path(std::move(p)), snap_ts(ts) {}
    std::string path;
    long long snap_ts;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string&) override {}
    std::optional<Snap> wait_snap(const std::string& req, double) override {
        write_file(path, jpeg_encode(Image(1280, 720, {90, 90, 90}), 90));
        Snap s;
        s.req = req;
        s.ok = true;
        s.path = path;
        s.ts = snap_ts;
        return s;
    }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

Event lf_event(const std::string& rule_type, const std::string& cls, BBox box) {
    Event ev;
    ev.rule_id = 9;
    ev.rule_type = rule_type;
    ev.event_type = rule_type;
    ev.severity = "warning";
    ev.title = rule_type;
    ev.camera_id = "3";
    ev.ts = T0;
    ev.track = 5;
    ev.cls = cls;
    ev.conf = 0.8;
    ev.bbox = box;
    ev.label = cls;
    return ev;
}

json lf_image(const std::string& path, int* width = nullptr) {
    std::string text, jpg;
    REQUIRE(read_file(path, text));
    if (width) {
        REQUIRE(read_file(path.substr(0, path.size() - 5) + ".jpg", jpg));
        Image img;
        REQUIRE(jpeg_decode(jpg, img));
        *width = img.w;
    }
    return json::parse(text)["details"]["image"];
}

}  // namespace

TEST_CASE("events person_crop: fire is the full frame; a vehicle is cropped only where it really is") {
    std::string dir = tmpdir();
    LfSnap eng(dir + "/s.jpg", T0 + 300);
    Signal stop;
    std::optional<BBox> at;
    EventPipeline pipe(dir + "/spool", &eng, [](const std::string&) { return json(); }, nullptr, stop, 2.0, 10.0, 200, 2000,
                       85, [&](const std::string&, const std::vector<TrackKey>&, long long) { return at; });
    pipe.set_image_mode("person_crop", 480);
    int w = 0;
    // fire: the annotated frame, not an ~80 px crop of the flame box
    at = BBox{0.5, 0.5, 0.05, 0.08};
    json im = lf_image(pipe.build(lf_event("fire_smoke", "fire", {0.5, 0.5, 0.05, 0.08}), "ev-1"), &w);
    CHECK(im["src"] == "overview");
    CHECK(im["view"] == "full_frame");
    CHECK(w == 1280);
    // speed: the car is not in the snapped frame (300 ms later, it left): no crop of empty road
    at.reset();
    im = lf_image(pipe.build(lf_event("speed", "car", {0.4, 0.4, 0.16, 0.13}), "ev-2"));
    CHECK(im["src"] == "overview_fallback");
    // ... leaving at the frame edge (a sliver): the frame, not a strip
    at = BBox{0.95, 0.45, 0.16, 0.13};
    im = lf_image(pipe.build(lf_event("vehicle_access", "car", {0.8, 0.45, 0.16, 0.13}), "ev-3"));
    CHECK(im["src"] == "overview_fallback");
    // ... really there: the crop
    at = BBox{0.42, 0.4, 0.16, 0.13};
    im = lf_image(pipe.build(lf_event("plate_recognition", "car", {0.4, 0.4, 0.16, 0.13}), "ev-4"), &w);
    CHECK(im["src"] == "snap_crop");
    CHECK(im["view"] == "crop");
    CHECK(w <= 480);
    // intrusion (2026-11-23): the full frame with the zone and the person's box, not a crop of the person
    at = BBox{0.42, 0.3, 0.1, 0.3};
    im = lf_image(pipe.build(lf_event("intrusion", "person", {0.42, 0.3, 0.1, 0.3}), "ev-5"), &w);
    CHECK(im["src"] == "overview");
    CHECK(im["view"] == "full_frame");
    CHECK(w == 1280);
    rm_rf(dir);
}

TEST_CASE("default event label: the Vietnamese type, no track id") {
    auto r = mkr<Intrusion>("intrusion", json::object());
    Obj o = person(1402478087, 0.4, 0.4);
    Event ev = r->make_event(T0, &o, json::object());
    CHECK(ev.label == std::optional<std::string>("Người"));
}
