// Ports of runner/tests/test_plates_v08.py (v0.8.0 plate reading: decision on zone exit, one vehicle across several
// tracks, per-plate dedupe, best-shot event images with the bbox redrawn at the snapped frame, plate crop, per-camera
// read interval) and of the plate tests of runner/tests/test_rules.py.
#include "helpers.hpp"

#include <utime.h>

#include <algorithm>
#include <cmath>
#include <ctime>

#include "core.hpp"
#include "events.hpp"
#include "image.hpp"

using namespace t;

namespace {

// test_plates_v08.py mk(): plate_recognition with alert_on "all" unless the config says otherwise
std::shared_ptr<PlateRecognition> p8_mk(const json& config, int rid = 1) {
    json cfg = {{"alert_on", "all"}};
    for (auto it = config.begin(); it != config.end(); ++it) cfg[it.key()] = it.value();
    return mkr<PlateRecognition>("plate_recognition", cfg, rid);
}

// test_plates_v08.py plate(): Attr with raw {"area", "box"}
Attr p8_plate(int track, const std::string& text, long long ts, const std::string& cls = "car", double conf = 0.8,
              double area = 1500, const json& box = json()) {
    Attr a;
    a.cam = "3";
    a.track = track;
    a.kind = "plate";
    a.text = text;
    a.conf = conf;
    a.cls = cls;
    a.ts = ts;
    a.raw = {{"area", area},
             {"box", box.is_null() ? json{{"x", 0.45}, {"y", 0.6}, {"w", 0.05}, {"h", 0.03}} : box}};
    return a;
}

// test_plates_v08.py frames(): seq of obj lists -> (events, last ts)
std::pair<std::vector<Event>, long long> p8_frames(CameraRules& cr, const std::vector<Frame>& seq, long long start = T0,
                                                   double fps = 10) {
    std::vector<Event> out;
    long long ts = start;
    for (size_t i = 0; i < seq.size(); ++i) {
        ts = start + static_cast<long long>(static_cast<double>(i) * 1000 / fps);
        auto e = cr.on_boxes(boxes_msg(ts, seq[i]));
        out.insert(out.end(), e.begin(), e.end());
    }
    return {out, ts};
}

std::vector<Event> p8_cat(std::vector<Event> a, const std::vector<Event>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Obj car(int track, double x = 0.5, double y = 0.5, double w = 0.05, double h = 0.2, const std::string& cls = "car") {
    return person(track, x, y, w, h, 0.9, false, cls);
}

// test_plates_v08.py ShotEngine: every snap returns a 1920x1080 image (gray; blue right of x = 0.35, so the plate
// crop shows where the plate box went) with the given frame ts
class P8ShotEngine : public IEngine {
public:
    P8ShotEngine(std::string p, long long t) : path(std::move(p)), ts(t) {}
    std::string path;
    long long ts;
    std::vector<std::string> sent;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string& req) override { sent.push_back(req); }
    std::optional<Snap> wait_snap(const std::string& req, double) override {
        Image img(1920, 1080, {90, 90, 90});
        fill_rect(img, static_cast<int>(0.35 * 1920), 0, 1919, 1079, {90, 90, 220});
        write_file(path, jpeg_encode(img, 90));
        Snap s;
        s.req = req;
        s.ok = true;
        s.path = path;
        s.ts = ts;
        return s;
    }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

json p8_nocam(const std::string&) { return json(); }

// Core with stubs (as test_core_engine.cpp's Rig) for the crop_only sync test
class P8Api : public IApi {
public:
    json get_config() override { return json::object(); }
    void post_status(const json&) override {}
    json post_event(const json&) override { return {}; }
    json post_counters(const json&) override { return {}; }
    json post_attendance(const json&) override { return {}; }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return {}; }
    std::string get_bytes(const std::string&) override { return ""; }
};

class P8Engine : public IEngine {
public:
    std::vector<json> sent;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json& cmd) override {
        sent.push_back(cmd);
        return true;
    }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string&) override {}
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

struct P8Rig {
    std::string dir = tmpdir();
    P8Api api;
    P8Engine eng;
    NullMqttBus mq;
    std::unique_ptr<Core> core;
    P8Rig() {
        Settings s;
        s.spool_dir = dir + "/spool";
        s.models_dir = "/var/lib/aibox/models";
        core = std::make_unique<Core>(s, &api, &eng, &mq, false);
    }
    ~P8Rig() {
        core.reset();
        rm_rf(dir);
    }
};

using CropOnly = std::map<std::string, std::optional<std::vector<int>>>;

}  // namespace

// ================================================================== test_plates_v08.py
TEST_CASE("decided_when_leaving_the_zone_not_when_the_track_ends") {
    // Two disagreeing reads inside the zone, neither sure enough to decide on: the best one is decided 2 frames after
    // the vehicle leaves the zone, not 10 s later when the track disappears.
    auto r = p8_mk({{"polygon", square()}});
    CameraRules cr("3", {r});
    p8_frames(cr, rep({car(1, 0.5, 0.6, 0.2, 0.15)}, 3));
    CHECK(cr.on_attr(p8_plate(1, "30A12345", T0 + 100, "car", 0.7)).empty());
    CHECK(cr.on_attr(p8_plate(1, "30A12845", T0 + 200, "car", 0.6)).empty());
    std::vector<Frame> seq;
    for (int i = 1; i < 14; ++i) seq.push_back({car(1, 0.5, 0.6 - 0.05 * i, 0.2, 0.15)});
    auto [ev, last] = p8_frames(cr, seq, T0 + 300);
    (void)last;
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "30A12345");
    CHECK(ev[0].ts <= T0 + 300 + 1300);  // 2 frames after leaving the zone, still on screen
}

TEST_CASE("no_rule_wide_cooldown_but_one_event_per_plate") {
    auto r = p8_mk({{"cooldown_s", 30}});
    CameraRules cr("3", {r});
    p8_frames(cr, {{car(1, 0.3, 0.5, 0.2), car(2, 0.7, 0.5, 0.2)}});
    std::vector<Event> ev;
    for (long long tt : {1, 2}) {
        ev = p8_cat(ev, cr.on_attr(p8_plate(1, "30A12345", T0 + tt)));
        ev = p8_cat(ev, cr.on_attr(p8_plate(2, "51G99999", T0 + tt)));
    }
    ev = p8_cat(ev, p8_frames(cr, {{car(1, 0.3, 0.5, 0.2), car(2, 0.7, 0.5, 0.2)}}, T0 + 100).first);
    std::vector<std::string> plates;
    for (const auto& e : ev) plates.push_back(e.extra["plate"].get<std::string>());
    std::sort(plates.begin(), plates.end());
    CHECK(plates == std::vector<std::string>{"30A12345", "51G99999"});  // both vehicles reported
    p8_frames(cr, {{car(5, 0.3, 0.5, 0.2)}}, T0 + 3000);  // same plate again within the window
    CHECK([&] { auto a_ = cr.on_attr(p8_plate(5, "30A12345", T0 + 3001)); auto b_ = cr.on_attr(p8_plate(5, "30A12345", T0 + 3002)); return p8_cat(a_, b_); }().empty());
}

// Python: car <-> truck tracks (coco6). vehicle_det has car / motorbike only (R1): the same rule for two class tracks
// of one vehicle (a box seen as car and motorbike at once, IoU >= link_iou)
TEST_CASE("car_and_motorbike_tracks_of_one_vehicle_share_the_plate_and_one_event") {
    auto r = p8_mk(json::object());
    CameraRules cr("3", {r});
    Frame both = {car(7, 0.5, 0.5, 0.2, 0.15), car(3, 0.505, 0.5, 0.2, 0.15, "motorbike")};
    p8_frames(cr, rep(both, 2));
    auto ev = [&] { auto a_ = cr.on_attr(p8_plate(7, "37A42906", T0 + 50)); auto b_ = cr.on_attr(p8_plate(3, "37A42906", T0 + 60, "motorbike")); return p8_cat(a_, b_); }();
    ev = p8_cat(ev, p8_frames(cr, {both}, T0 + 100).first);
    CHECK(ev.size() == 1);
    CHECK(r->root({"motorbike", 3}) == r->root({"car", 7}));
}

TEST_CASE("motorbike_id_switch_continues_the_vehicle_but_not_a_decided_one") {
    auto r = p8_mk({{"decide_after_s_motorbike", 0}});  // decided by its reads only
    CameraRules cr("3", {r});
    p8_frames(cr, rep({car(10, 0.5, 0.6, 0.05, 0.2, "motorbike")}, 3));
    cr.on_attr(p8_plate(10, "14AA64013", T0 + 100, "motorbike", 0.6));  // unsure: not decided yet
    // lost for 0.2 s, found again as track 11 a little further
    p8_frames(cr, {{}, {}, {car(11, 0.5, 0.58, 0.05, 0.2, "motorbike")}}, T0 + 300);
    CHECK(r->root({"motorbike", 11}) == TrackKey{"motorbike", 10});
    auto ev = cr.on_attr(p8_plate(11, "14AA64013", T0 + 700, "motorbike"));
    ev = p8_cat(ev, p8_frames(cr, {{car(11, 0.5, 0.58, 0.05, 0.2, "motorbike")}}, T0 + 750).first);
    CHECK(ev.size() == 1);  // a sure read of the same vehicle
    // a new track where a decided vehicle was lost stays separate (another vehicle following closely)
    p8_frames(cr, {{}, {car(12, 0.5, 0.57, 0.05, 0.2, "motorbike")}}, T0 + 800);
    CHECK(r->root({"motorbike", 12}) == TrackKey{"motorbike", 12});
}

TEST_CASE("crop_only_follows_the_vehicle_root") {
    auto r = p8_mk({{"polygon", square()}});
    CameraRules cr("3", {r});
    p8_frames(cr, {{car(1, 0.5, 0.5, 0.2)}});
    for (long long tt : {1, 2}) cr.on_attr(p8_plate(1, "30A12345", T0 + tt));
    auto co = cr.crop_only({car(1, 0.5, 0.5, 0.2)});
    REQUIRE(co);
    CHECK((*co)["car"] == std::optional<std::vector<int>>(std::vector<int>{}));  // decided: no more reads
}

TEST_CASE("best_shot_requested_and_attached_to_the_event") {
    auto r = p8_mk({{"early_conf", 2}});  // never decided on a read: the shot follows the vehicle's best read
    CameraRules cr("3", {r});
    p8_frames(cr, {{car(4, 0.5, 0.5, 0.2)}});
    cr.on_attr(p8_plate(4, "51A80595", T0 + 10, "car", 0.8, 900));
    auto [want, drop] = cr.take_shots();
    std::vector<TrackKey> keys;
    for (const auto& [rule, k] : want) keys.push_back(k);
    CHECK(keys == std::vector<TrackKey>{{"car", 4}});
    CHECK(drop.empty());
    r->set_shot({"car", 4}, "shot-a", T0 + 10, {{"x", 0.45}, {"y", 0.6}, {"w", 0.04}, {"h", 0.03}}, std::nullopt);
    // a clearly better read: new shot, the old one discarded
    cr.on_attr(p8_plate(4, "51A80995", T0 + 500, "car", 0.8, 2000));
    auto s2 = cr.take_shots();
    CHECK(s2.first.size() == 1);
    r->set_shot({"car", 4}, "shot-b", T0 + 500, {{"x", 0.44}, {"y", 0.62}, {"w", 0.06}, {"h", 0.04}}, std::nullopt);
    auto s3 = cr.take_shots();
    CHECK(s3.second == std::vector<std::string>{"shot-a"});
    REQUIRE(r->shots.get({"car", 4}));
    CHECK(*r->shots.get({"car", 4}) == "shot-b");
    cr.on_attr(p8_plate(4, "51A80995", T0 + 600, "car", 0.8, 900));  // not better: no new shot
    auto s4 = cr.take_shots();
    CHECK(s4.first.empty());
    CHECK(s4.second.empty());
}

TEST_CASE("event_carries_shot_and_plate_box_and_uncertain_title") {
    auto r = p8_mk(json::object());
    CameraRules cr("3", {r});
    p8_frames(cr, {{car(4, 0.5, 0.5, 0.2)}});
    cr.on_attr(p8_plate(4, "51A80595", T0 + 10, "car", 0.7));  // not sure enough to decide on
    cr.take_shots();
    r->set_shot({"car", 4}, "shot-x", T0 + 10, {{"x", 0.45}, {"y", 0.6}, {"w", 0.04}, {"h", 0.03}}, std::nullopt);
    auto ev = cr.on_attr(p8_plate(4, "51A80595", T0 + 20));  // sure: decided (no new shot 10 ms after the last)
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].shot == std::optional<std::string>("shot-x"));
    CHECK(ev[0].plate_ts == std::optional<long long>(T0 + 10));
    CHECK(ev[0].keys == std::vector<TrackKey>{{"car", 4}});
    CHECK(ev[0].extra["certain"] == true);
    CHECK(starts_with(ev[0].title, "Biển số: "));
    auto r2 = p8_mk(json::object());
    CameraRules cr2("3", {r2});
    p8_frames(cr2, {{car(5, 0.5, 0.5, 0.2)}});
    cr2.on_attr(p8_plate(5, "5180595", T0 + 10));  // not a VN layout
    auto ev2 = p8_frames(cr2, rep({}, 3), T0 + 11000).first;
    REQUIRE(!ev2.empty());
    CHECK(ev2[0].title.find("chưa chắc chắn") != std::string::npos);
    CHECK(ev2[0].extra["certain"] == false);
}

TEST_CASE("unused_shots_discarded_when_the_vehicle_is_gone") {
    auto r = p8_mk({{"alert_on", "blacklist"}});  // never alerts -> the shot is never used
    CameraRules cr("3", {r});
    p8_frames(cr, {{car(4, 0.5, 0.5, 0.2)}});
    cr.on_attr(p8_plate(4, "51A80595", T0 + 10));
    cr.take_shots();
    r->set_shot({"car", 4}, "shot-z", T0 + 10, json(), std::nullopt);
    p8_frames(cr, rep({}, 3), T0 + 11000);
    CHECK(cr.take_shots().second == std::vector<std::string>{"shot-z"});
}

TEST_CASE("vehicle_access_takes_no_shots") {
    auto va = std::make_shared<VehicleAccess>(
        json{{"id", 2}, {"camera_id", 3}, {"type", "vehicle_access"}, {"config", {{"line", {{0, 0.5}, {1, 0.5}}}}}}, nullptr);
    CameraRules cr("3", {va});
    p8_frames(cr, {{car(4, 0.5, 0.5, 0.2)}});
    cr.on_attr(p8_plate(4, "51A80595", T0 + 10));
    auto s = cr.take_shots();
    CHECK(s.first.empty());
    CHECK(s.second.empty());
}

TEST_CASE("box_at_interpolates_between_processed_frames") {
    CameraRules cr("3", {});
    cr.on_boxes(boxes_msg(1000, {car(1, 0.3, 0.5, 0.2, 0.2)}));
    cr.on_boxes(boxes_msg(1100, {car(1, 0.5, 0.5, 0.2, 0.2)}));
    auto b = cr.box_at({{"car", 1}}, 1050);
    REQUIRE(b);
    CHECK(std::abs(b->x - 0.3) < 1e-3);
    CHECK(std::abs(b->w - 0.2) < 1e-3);
    auto b2 = cr.box_at({{"car", 1}}, 1150);  // nearest within 250 ms
    REQUIRE(b2);
    CHECK(b2->x == 0.4);
    CHECK(!cr.box_at({{"car", 1}}, 2000));
    auto b3 = cr.box_at({{"car", 9}, {"car", 1}}, 1100);  // any of the vehicle's tracks
    REQUIRE(b3);
    CHECK(b3->x == 0.4);
}

TEST_CASE("snap_ts_parsed") {
    auto m = parse_line(R"({"t":"snap","req":"a","ok":true,"path":"/x.jpg","ts":1234})");
    REQUIRE(m);
    const Snap* s = std::get_if<Snap>(&*m);
    REQUIRE(s);
    CHECK(s->ts == std::optional<long long>(1234));
}

TEST_CASE("pipeline_uses_the_shot_redraws_bbox_and_adds_plate_crop") {
    std::string dir = tmpdir();
    CameraRules cr("3", {});
    const double xs[] = {0.30, 0.35, 0.40};
    for (int i = 0; i < 3; ++i) cr.on_boxes(boxes_msg(1000 + 100 * i, {car(4, xs[i], 0.5, 0.2, 0.2)}));
    P8ShotEngine eng(dir + "/s.jpg", 1200);
    std::vector<json> sent;
    Signal stop;
    EventPipeline pipe(dir + "/spool", &eng, p8_nocam, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop, 2.0, 10.0, 200,
                       2000, 85,
                       [&](const std::string&, const std::vector<TrackKey>& keys, long long ts) { return cr.box_at(keys, ts); });
    auto r = p8_mk(json::object());
    Obj o = car(4, 0.9, 0.5, 0.2, 0.2);
    Event ev = r->make_event(3000, &o, json::object(), std::string("Biển số: 51A-805.95"));
    ev.shot = "shot-1";
    ev.keys = {{"car", 4}};
    ev.plate_ts = 1000;
    ev.plate_box = BBox{0.28, 0.55, 0.04, 0.03};
    pipe.submit(ev);
    CHECK(eng.sent.empty());  // no new snap: the shot is used
    auto item = pipe.pop_queued();
    REQUIRE(item);
    CHECK(item->second == "shot-1");
    std::string path = pipe.build(item->first, item->second);
    std::string text;
    REQUIRE(read_file(path, text));
    json payload = json::parse(text);
    // box of the snapped frame (ts 1200), not the event's
    CHECK(std::abs(payload["details"]["bbox"]["x"].get<double>() - 0.3) < 1e-3);
    // plate moved with the vehicle (+0.10) -> 0.38: build() works on a copy of the event, so this checks it through
    // the plate crop (cut around the moved box: x 0.34 .. 0.46, inside the blue part of the snap; the event's own
    // plate box at 0.28 would be centred in the gray part)
    Image pc;
    std::string crop;
    REQUIRE(read_file(path.substr(0, path.size() - 5) + ".crop.jpg", crop));
    REQUIRE(jpeg_decode(crop, pc));
    Rgb mid = pc.get(pc.w / 2, pc.h / 2);
    CHECK(mid.b > mid.r + 60);
    pipe.upload_pending();
    REQUIRE(!sent.empty());
    CHECK(sent[0]["media"][0]["label"] == "plate_crop");
    rm_rf(dir);
}

TEST_CASE("pipeline_drops_a_stale_box_when_the_track_is_gone") {
    std::string dir = tmpdir();
    CameraRules cr("3", {});
    cr.on_boxes(boxes_msg(1000, {car(4, 0.5, 0.5, 0.2)}));
    P8ShotEngine eng(dir + "/s.jpg", 9000);
    Signal stop;
    EventPipeline pipe(dir + "/spool", &eng, p8_nocam, nullptr, stop, 2.0, 10.0, 200, 2000, 85,
                       [&](const std::string&, const std::vector<TrackKey>& keys, long long ts) { return cr.box_at(keys, ts); });
    Obj o = car(4, 0.5, 0.5, 0.2);
    Event ev = p8_mk(json::object())->make_event(1000, &o, json::object(), std::string("x"));
    // Python calls pipe._realign(ev, 9000) directly; realign is private here: build() realigns at the snap ts (9000)
    std::string path = pipe.build(ev, "ev-x");
    std::string text;
    REQUIRE(read_file(path, text));
    CHECK(json::parse(text)["details"]["bbox"].is_null());
    rm_rf(dir);
}

TEST_CASE("plate_interval_only_when_every_plate_reader_has_a_zone") {
    json zone = {{"type", "plate_recognition"}, {"config", {{"polygon", square()}}}};
    json whole = {{"type", "plate_recognition"}, {"config", json::object()}};
    json access = {{"type", "vehicle_access"}, {"config", {{"line", {{0, 0.5}, {1, 0.5}}}}}};
    json other = {{"type", "intrusion"}, {"config", {{"polygon", square()}}}};
    REQUIRE(rule_type("plate_recognition")->zone_read_interval_s);
    CHECK(plate_interval({zone, other}) == rule_type("plate_recognition")->zone_read_interval_s);
    CHECK(!plate_interval({zone, whole}));
    CHECK(!plate_interval({zone, access}));
    CHECK(!plate_interval({other}));
}

TEST_CASE("two_overlapping_motorbikes_stay_two_vehicles") {
    // Same class + overlapping boxes = two vehicles one behind the other (the detector's NMS merges real duplicates).
    auto r = p8_mk(json::object());
    CameraRules cr("3", {r});
    p8_frames(cr, rep({car(34, 0.5, 0.6, 0.05, 0.2, "motorbike"), car(35, 0.5, 0.61, 0.05, 0.2, "motorbike")}, 3));
    CHECK(r->root({"motorbike", 35}) != r->root({"motorbike", 34}));
}

TEST_CASE("sweep_shots_removes_only_old_shot_files") {
    std::string dir = tmpdir();
    std::string old_p = dir + "/shot-1-a.jpg", new_p = dir + "/shot-1-b.jpg", other = dir + "/ev-1.jpg";
    for (const auto& p : {old_p, new_p, other}) write_file(p, "x");
    utimbuf tb;
    tb.actime = tb.modtime = std::time(nullptr) - 500;
    utime(old_p.c_str(), &tb);
    utime(other.c_str(), &tb);
    CHECK(sweep_shots(dir) == 1);
    CHECK(!file_exists(old_p));
    CHECK(file_exists(new_p));
    CHECK(file_exists(other));
    rm_rf(dir);
}

TEST_CASE("vehicle_lost_inside_the_zone_is_decided_after_a_second_not_ten") {
    auto r = p8_mk({{"polygon", square()}});
    CameraRules cr("3", {r});
    p8_frames(cr, rep({car(1, 0.5, 0.6, 0.05, 0.2, "motorbike")}, 3));
    cr.on_attr(p8_plate(1, "14AA42770", T0 + 100, "motorbike", 0.6));  // unsure: not decided on the read
    auto ev = p8_frames(cr, rep({}, 8), T0 + 300).first;  // gone (0.8 s): not yet
    CHECK(ev.empty());
    ev = p8_frames(cr, rep({}, 6), T0 + 1100).first;  // 1 s after the last box
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "14AA42770");
    CHECK(ev[0].ts <= T0 + 1700);
}

TEST_CASE("history_keeps_boxes_long_enough_for_a_late_event") {
    CameraRules cr("3", {});
    for (int i = 0; i < 100; ++i)  // 10 s at 10 fps
        cr.on_boxes(boxes_msg(1000 + 100 * i, {car(4, 0.1 + 0.005 * i)}));
    CHECK(cr.box_at({{"car", 4}}, 1500).has_value());
}

TEST_CASE("box_at_uses_the_frames_detection_box_not_the_smoothed_one") {
    std::string line =
        R"({"t":"boxes","cam":"3","ts":1000,"w":1920,"h":1080,"objs":[{"x":0.30,"y":0.4,"w":0.2,"h":0.2,"cx":0.45,)"
        R"("cy":0.5,"rx":0.35,"ry":0.4,"rw":0.2,"rh":0.2,"cls":"car","conf":0.9,"track":4,"held":false}]})";
    auto m = parse_line(line);
    REQUIRE(m);
    const Boxes* msg = std::get_if<Boxes>(&*m);
    REQUIRE(msg);
    CameraRules cr("3", {});
    cr.on_boxes(*msg);
    auto b = cr.box_at({{"car", 4}}, 1000);
    REQUIRE(b);
    CHECK(b->x == 0.35);                    // detection box of that very frame
    CHECK(msg->objs[0].bbox().x == 0.30);  // LiveView keeps the smoothed one
}

// ================================================================== test_rules.py (plates)
TEST_CASE("plate_normalize_format") {
    CHECK(normalize_plate(std::string("30A-123.45")) == "30A12345");
    CHECK(normalize_plate(std::string(" 51g 999.99 ")) == "51G99999");
    CHECK(format_plate("30A12345") == "30A-123.45");
    CHECK(format_plate("30A1234") == "30A-1234");
    CHECK(format_plate("29X112345") == "29X1-123.45");
}

TEST_CASE("plate_blacklist") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates = {json{{"plate", "30A-123.45"}, {"list", "black"}, {"owner", "X"}},
                   json{{"plate", "51G99999"}, {"list", "white"}, {"owner", "Y"}}};
    auto r = mkr<PlateRecognition>("plate_recognition", {{"alert_on", "blacklist"}}, 1, ctx);
    run_frames(*r, {{car(8, 0.5, 0.5, 0.2, 0.15), car(9, 0.3, 0.5, 0.2, 0.15)}});
    std::vector<Event> ev;
    for (const char* text : {"30A12345", "30A12845", "30A-123.45", "30A12345"}) ev = p8_cat(ev, r->attr(plate_attr(8, text), T0 + 10));
    for (int i = 0; i < 3; ++i) ev = p8_cat(ev, r->attr(plate_attr(9, "51G99999"), T0 + 10));
    ev = p8_cat(ev, run_frames(*r, {{car(8, 0.5, 0.5, 0.2, 0.15), car(9, 0.3, 0.5, 0.2, 0.15)}}, 10, T0 + 100));
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.event_type == "plate");
    CHECK(e.severity == "critical");
    CHECK(e.track == std::optional<int>(8));
    CHECK(e.extra["plate"] == "30A12345");
    CHECK(e.extra["list"] == "black");
    CHECK(e.extra["owner"] == "X");
    CHECK(e.label == std::optional<std::string>("30A-123.45"));
    CHECK(r->labels[TrackKey{"car", 9}] == "51G-999.99");
    CHECK(r->violating.count({"car", 8}) == 1);
    auto req = r->required_caps();
    std::set<std::string> rs(req.begin(), req.end());
    for (const char* k : {"plate:detect", "plate:read", "detect:car"}) CHECK(rs.count(k) == 1);
}

TEST_CASE("plate_unknown_and_attr_without_cls") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates = {json{{"plate", "51G99999"}, {"list", "white"}}};
    auto r = mkr<PlateRecognition>("plate_recognition", {{"alert_on", "unknown"}}, 1, ctx);
    run_frames(*r, {{car(1, 0.5, 0.5, 0.2, 0.2, "motorbike"), car(2, 0.3, 0.5, 0.2)}});
    std::vector<Event> ev;
    for (int i = 0; i < 2; ++i) {
        ev = p8_cat(ev, r->attr(plate_attr(1, "29C11111", 0.9, ""), T0));
        ev = p8_cat(ev, r->attr(plate_attr(2, "51G99999", 0.9, ""), T0));
    }
    ev = p8_cat(ev, run_frames(*r, {{car(1, 0.5, 0.5, 0.2, 0.2, "motorbike"), car(2, 0.3, 0.5, 0.2)}}, 10, T0 + 100));
    std::vector<std::pair<std::string, std::string>> got;
    for (const auto& e : ev) got.emplace_back(e.cls.value_or(""), e.extra["plate"].get<std::string>());
    CHECK(got == std::vector<std::pair<std::string, std::string>>{{"motorbike", "29C11111"}});
    CHECK(r->attr(plate_attr(1, "29", 0.9, ""), T0).empty());  // too short, ignored
}

TEST_CASE("plate_decided_when_track_gone") {
    auto r = mkr<PlateRecognition>("plate_recognition", {{"alert_on", "all"}}, 1, std::make_shared<RuleContext>());
    run_frames(*r, {{car(3, 0.5, 0.5, 0.2)}});
    CHECK(r->attr(plate_attr(3, "30A12345", 0.6), T0).empty());  // unsure: not decided on the read
    auto ev = run_frames(*r, rep({}, 3), 10, T0 + 11000);  // > track_gc_s later
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "30A12345");
}

TEST_CASE("plate_early_decision_and_vehicle_attrs") {
    // the attributes are kept per camera (CameraRules::vehicle_attrs) and merged into the vehicle's events
    std::shared_ptr<PlateRecognition> r =
        mkr<PlateRecognition>("plate_recognition", {{"alert_on", "all"}}, 1, std::make_shared<RuleContext>());
    CameraRules cr("3", {r});
    cr.on_boxes(boxes_msg(T0, {car(4, 0.5, 0.5, 0.2, 0.15)}));
    Attr va;
    va.cam = "3";
    va.track = 4;
    va.kind = "vehicle_attr";
    va.cls = "car";
    va.conf = 0.8;
    va.raw = {{"brand", "Toyota"}, {"color", "light"}, {"seat", "5_seat"}};
    CHECK(cr.on_attr(va).empty());
    auto ev = cr.on_attr(plate_attr(4, "51A80595", 0.7));         // unsure
    ev = p8_cat(ev, cr.on_attr(plate_attr(4, "51A8O595", 0.9)));  // sure, but not a VN layout (letter O)
    ev = p8_cat(ev, cr.on_attr(plate_attr(4, "51A80595", 0.9, "car", std::nullopt, 900)));  // sure, plate too small
    CHECK(ev.empty());
    ev = p8_cat(ev, cr.on_attr(plate_attr(4, "51A80595", 0.8)));  // sure, valid, near: decided at once
    CHECK(r->decided.contains({"car", 4}));
    ev = p8_cat(ev, cr.on_boxes(boxes_msg(T0 + 100, {car(4, 0.5, 0.5, 0.2, 0.15)})));  // its event, with its shot
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "51A80595");
    CHECK(ev[0].extra["valid"] == true);
    CHECK(ev[0].extra["reads"] == 4);
    CHECK(ev[0].extra["brand"] == "Toyota");
    CHECK(ev[0].extra["color"] == "light");
    CHECK(ev[0].extra["seat"] == "5_seat");
    CHECK(ev[0].extra["seats"] == 5);
    CHECK(ev[0].extra["body_type"] == "car");
    CHECK(ev[0].extra["attr_conf"] == 0.8);
    CHECK(r->attr(va, T0).empty());  // the rule itself keeps nothing of them
}

TEST_CASE("plate_track_gone_prefers_valid_text") {
    auto r = mkr<PlateRecognition>("plate_recognition", {{"alert_on", "all"}}, 1, std::make_shared<RuleContext>());
    run_frames(*r, {{car(5, 0.5, 0.5, 0.2)}});
    r->attr(plate_attr(5, "51A8O59", 0.95), T0);  // surer but not a valid layout
    r->attr(plate_attr(5, "51A80595", 0.4), T0);
    auto ev = run_frames(*r, rep({}, 3), 10, T0 + 11000);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "51A80595");
}

TEST_CASE("plate_zone_reads_only_vehicles_inside") {
    // Detection / tracking stay whole-frame; with a zone only vehicles whose box centre is inside get plate reads
    // (crop_only to the engine), and a decided plate stops being read.
    std::shared_ptr<PlateRecognition> r = mkr<PlateRecognition>(
        "plate_recognition", {{"alert_on", "all"}, {"polygon", square()}}, 1, std::make_shared<RuleContext>());
    CameraRules cr("3", {r});
    Obj inside = car(1, 0.5, 0.5, 0.2), outside = car(2, 0.9, 0.5, 0.1), bike = car(3, 0.5, 0.5, 0.05, 0.2, "motorbike");
    cr.on_boxes(boxes_msg(T0, {inside, outside, bike}));
    auto co = cr.crop_only({inside, outside, bike});
    REQUIRE(co);
    CHECK(*co == CropOnly{{"car", std::vector<int>{1}}, {"motorbike", std::vector<int>{3}}});  // vehicle_det classes
    for (int i = 0; i < 2; ++i) cr.on_attr(plate_attr(1, "30A12345"));
    CHECK(r->decided.contains({"car", 1}));
    co = cr.crop_only({inside, outside, bike});
    REQUIRE(co);
    CHECK((*co)["car"] == std::optional<std::vector<int>>(std::vector<int>{}));  // decided: no more reads
    // no zone = every vehicle not decided yet (Python: None = every track, decided ones too - C3 plate flow)
    std::shared_ptr<PlateRecognition> whole = mkr<PlateRecognition>("plate_recognition", json::object());
    CameraRules wr("3", {whole});
    wr.on_boxes(boxes_msg(T0, {inside}));
    auto co2 = wr.crop_only({inside});
    REQUIRE(co2);
    CHECK(*co2 == CropOnly{{"car", std::vector<int>{1}}, {"motorbike", std::vector<int>{}}});
    std::shared_ptr<VehicleAccess> va =
        mkr<VehicleAccess>("vehicle_access", {{"line", {{0, 0.5}, {1, 0.5}}}, {"classes", {"car"}}}, 2);
    CameraRules both("3", {r, va});
    both.on_boxes(boxes_msg(T0 + 100, {inside, outside, bike}));
    auto co3 = both.crop_only({inside, outside, bike});
    REQUIRE(co3);
    // vehicle_access (line, no zone) still needs every car it has not decided itself (car 1 is decided by the zone
    // reader only); the union of the readers
    CHECK(*co3 == CropOnly{{"car", std::vector<int>{1, 2}}, {"motorbike", std::vector<int>{3}}});
    // rules that do not read plates: nothing sent
    std::shared_ptr<SpeedZone> sz = mkr<SpeedZone>("speed", {{"polygon", square()}, {"distance_m", 10}});
    CHECK(!CameraRules("3", {sz}).crop_only({inside}));
}

TEST_CASE("crop_only_sync_sends_changes_and_clears") {
    // Python uses a stand-in rule set whose crop_only() returns {"car": [1], "bus": None}. Here a real CameraRules
    // gives the same commands: a zone plate reader for cars (car 1 inside) + a whole-frame reader for the other vehicle
    // class (vehicle_det: motorbike; None = every track, never sent while nothing was restricted before).
    P8Rig rig;
    double tnow = 1000;
    rig.core->clock = [&] { return tnow; };
    std::shared_ptr<PlateRecognition> zone_cars =
        mkr<PlateRecognition>("plate_recognition", {{"polygon", square()}, {"classes", {"car"}}}, 1);
    std::shared_ptr<PlateRecognition> others =
        mkr<PlateRecognition>("plate_recognition", {{"classes", {"motorbike"}}}, 2);
    CameraRules rs("3", {zone_cars, others});
    std::vector<Obj> objs = {car(1, 0.5, 0.5, 0.2)};
    rs.on_boxes(boxes_msg(T0, objs));  // C3: only tracks a rule tracks (confirmed score) are read
    auto co = rs.crop_only(objs);
    REQUIRE(co);
    // C3: the whole-frame reader restricts too (its undecided motorbikes: none here)
    CHECK(*co == CropOnly{{"car", std::vector<int>{1}}, {"motorbike", std::vector<int>{}}});
    rig.core->sync_crop_only("3", &rs, objs);
    rig.core->sync_crop_only("3", &rs, objs);  // unchanged and recent: not resent
    CHECK(json(rig.eng.sent) == json::parse(R"([{"cmd": "crop_only", "id": "3", "cls": "car", "tracks": [1]},
                                               {"cmd": "crop_only", "id": "3", "cls": "motorbike", "tracks": []}])"));
    rig.core->sync_crop_only("3", nullptr, {});  // plate rule removed: lists cleared once
    rig.core->sync_crop_only("3", nullptr, {});
    REQUIRE(rig.eng.sent.size() == 4);
    std::vector<json> rest(rig.eng.sent.begin() + 2, rig.eng.sent.end());
    CHECK(json(rest) == json::parse(R"([{"cmd": "crop_only", "id": "3", "cls": "car", "tracks": null},
                                       {"cmd": "crop_only", "id": "3", "cls": "motorbike", "tracks": null}])"));
}
