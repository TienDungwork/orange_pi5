// Ports of runner/tests/test_events_mqtt.py (pipeline parts), test_rules_v05.py test_face_event_has_crop_media,
// test_high_v09.py person_crop / plate overview tests.
#include <dirent.h>

#include <memory>
#include <thread>

#include "annotate.hpp"
#include "api.hpp"
#include "events.hpp"
#include "helpers.hpp"
#include "image.hpp"

using namespace t;

namespace {

std::string make_jpeg(int w, int h, Rgb c) { return jpeg_encode(Image(w, h, c), 90); }

// the event an Intrusion rule (id 12, square zone) raises for person(17, conf 0.82) — built by hand (C2 rule)
Event intrusion_event() {
    Event ev;
    ev.rule_id = 12;
    ev.rule_type = "intrusion";
    ev.event_type = "intrusion";
    ev.severity = "warning";
    ev.title = "Xâm nhập vùng cấm";
    ev.camera_id = "3";
    ev.ts = T0;
    Obj o = person(17, 0.5, 0.5, 0.05, 0.2, 0.82);
    ev.track = 17;
    ev.cls = "person";
    ev.conf = 0.82;
    ev.bbox = o.bbox();
    ev.polygon = polygon_or_none(square());
    ev.label = "person 17";
    return ev;
}

class FakeEngine : public IEngine {
public:
    FakeEngine(std::string path, int w = 1280, int h = 720) : path_(std::move(path)), w_(w), h_(h) {}
    std::vector<std::pair<std::string, std::string>> snaps;
    std::optional<long long> snap_ts;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string& cam, const std::string& req) override { snaps.emplace_back(cam, req); }
    std::optional<Snap> wait_snap(const std::string& req, double) override {
        if (path_.empty()) return std::nullopt;
        write_file(path_, make_jpeg(w_, h_, {10, 20, 30}));
        Snap s;
        s.req = req;
        s.ok = true;
        s.path = path_;
        s.ts = snap_ts;
        return s;
    }
    std::vector<std::string> discarded;
    void discard_snap(const std::string& req) override { discarded.push_back(req); }
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }

private:
    std::string path_;
    int w_, h_;
};

json cam3(const std::string&) { return {{"code", "c3"}}; }
json nocam(const std::string&) { return json(); }

}  // namespace

TEST_CASE("payload_shape") {
    Event ev = intrusion_event();
    json p = build_payload(ev, {{"id", 3}, {"code", "c3"}}, std::string("QUJD"));
    std::set<std::string> keys;
    for (auto it = p.begin(); it != p.end(); ++it) keys.insert(it.key());
    CHECK(keys == std::set<std::string>{"source_event_id", "camera_code", "ai_rule_id", "event_type", "severity", "occurred_at",
                                        "image_base64", "details"});
    CHECK(p["source_event_id"] == "r12-cam3-t17-" + std::to_string(T0));
    CHECK(p["source_event_id"] == source_event_id(ev));
    CHECK(p["camera_code"] == "c3");
    CHECK(p["ai_rule_id"] == 12);
    CHECK(p["event_type"] == "intrusion");
    CHECK(p["severity"] == "warning");
    CHECK(ends_with(p["occurred_at"].get<std::string>(), "Z"));
    CHECK(p["occurred_at"].get<std::string>().find('T') != std::string::npos);
    const json& d = p["details"];
    CHECK(d["title"] == "Xâm nhập vùng cấm");
    CHECK(d["track_id"] == 17);
    CHECK(d["class"] == "person");
    CHECK(d["confidence"] == 0.82);
    CHECK(d["bbox"].size() == 4);
    CHECK(d["extra"] == json::object());
    CHECK(!build_payload(ev, json()).contains("image_base64"));
    CHECK(build_payload(ev, json())["camera_code"] == "3");
}

TEST_CASE("pipeline_snap_annotate_spool_upload") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, cam3, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    pipe.submit(intrusion_event());
    REQUIRE(!eng.snaps.empty());
    CHECK(eng.snaps[0].first == "3");
    auto item = pipe.pop_queued();
    REQUIRE(item);
    std::string path = pipe.build(item->first, item->second);
    CHECK(file_exists(path));
    CHECK(file_exists(path.substr(0, path.size() - 5) + ".jpg"));
    CHECK(!file_exists(dir + "/snap.jpg"));  // snap file consumed
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 1);
    Image img;
    REQUIRE(jpeg_decode(b64decode(sent[0]["image_base64"].get<std::string>()), img));
    CHECK(img.w == 1280);
    CHECK(img.h == 720);
    Rgb px = img.get(static_cast<int>(0.5 * 1280), static_cast<int>(0.5 * 720));
    CHECK(px.r > px.b);  // red-tinted zone fill
    CHECK(!list_json(dir + "/spool/sent").empty());
    CHECK(list_json(pipe.pending_dir).empty());
    rm_rf(dir);
}

TEST_CASE("pipeline_no_image_and_rejected") {
    std::string dir = tmpdir();
    Signal stop;
    FakeEngine eng("");
    EventPipeline pipe(dir, &eng, nocam, aiboxd_send([](const json&) { throw ApiError("bad", 422, "validation"); }), stop);
    pipe.build(intrusion_event(), "ev-1");
    CHECK(pipe.no_image == 1);
    pipe.upload_pending();
    CHECK(!list_json(dir + "/rejected").empty());
    CHECK(file_exists(dir + "/rejected/r12-cam3-t17-" + std::to_string(T0) + ".error.txt"));
    CHECK(pipe.metrics()["rejected"] == 1);
    CHECK(pipe.metrics()["pending"] == 0);
    rm_rf(dir);
}

TEST_CASE("pipeline_retry_keeps_pending") {
    std::string dir = tmpdir();
    Signal stop;
    int calls = 0;
    EventPipeline pipe(dir, nullptr, nocam,
                       aiboxd_send([&](const json&) {
                           calls++;
                           stop.set();  // make the retry wait return immediately
                           throw ApiError("down", 503);
                       }),
                       stop);
    pipe.build(intrusion_event(), "ev-2");
    CHECK(pipe.upload_pending() == false);
    CHECK(pipe.metrics()["pending"] == 1);
    CHECK(calls == 1);
    rm_rf(dir);
}

TEST_CASE("duplicate_409_counts_as_sent") {
    std::string dir = tmpdir();
    Signal stop;
    EventPipeline pipe(dir, nullptr, nocam, aiboxd_send([](const json&) { throw ApiError("dup", 409); }), stop);
    pipe.build(intrusion_event(), "ev-3");
    pipe.upload_pending();
    CHECK(pipe.metrics()["pending"] == 0);
    CHECK(pipe.uploaded == 1);
    rm_rf(dir);
}

TEST_CASE("face_event_has_crop_media") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    auto r = mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "all"}, {"min_votes", 1}}, 1, ctx_v05());
    run_frames(*r, {{person(1, 0.5, 0.5, 0.1, 0.4)}});
    auto evs = vote(*r, 1, unit(1), 1);
    REQUIRE(evs.size() == 1);
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, cam3, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    std::string path = pipe.build(evs[0], "ev-x");
    CHECK(file_exists(path.substr(0, path.size() - 5) + ".crop.jpg"));
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 1);
    const json& media = sent[0]["media"];
    CHECK(media[0]["label"] == "face_crop");
    CHECK(media[0]["media_type"] == "crop");
    Image crop;
    REQUIRE(jpeg_decode(b64decode(media[0]["content_base64"].get<std::string>()), crop));
    CHECK(std::max(crop.w, crop.h) <= 256);
    CHECK(list_json(pipe.pending_dir).empty());
    CHECK(!sent[0].contains("_crop_label"));
    CHECK(file_exists(dir + "/spool/sent/" + safe_name(source_event_id(evs[0])) + ".crop.jpg"));
    rm_rf(dir);
}

TEST_CASE("person_crop_mode_stores_only_the_person") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/s.jpg", 1920, 1080);
    EventPipeline pipe(dir + "/spool", &eng, nocam, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    pipe.set_image_mode("person_crop", 480);
    Event ev;
    ev.rule_id = 1;
    ev.rule_type = "face_recognition";
    ev.event_type = "face";
    ev.severity = "info";
    ev.title = "Nhân viên: A";
    ev.camera_id = "3";
    ev.ts = T0;
    ev.cls = "person";
    ev.track = 4;
    ev.bbox = BBox{0.4, 0.2, 0.1, 0.5};
    ev.label = "Nguyễn Văn A";
    ev.crop = true;
    pipe.build(ev, "ev-1");
    pipe.upload_pending();
    REQUIRE(sent.size() == 1);
    Image img;
    REQUIRE(jpeg_decode(b64decode(sent[0]["image_base64"].get<std::string>()), img));
    CHECK(std::max(img.w, img.h) <= 480);
    CHECK(img.h > img.w);  // the person, portrait, small
    CHECK(!sent[0].contains("media"));  // no separate face crop, no overview
    rm_rf(dir);
}

TEST_CASE("plate_event_overview_stored_smaller_plate_crop_from_full_size") {
    std::string raw = make_jpeg(1920, 1080, {90, 90, 90});
    Event ev;
    ev.rule_id = 1;
    ev.rule_type = "plate_recognition";
    ev.event_type = "plate";
    ev.severity = "info";
    ev.title = "Biển số: x";
    ev.camera_id = "3";
    ev.ts = T0;
    ev.bbox = BBox{0.4, 0.4, 0.2, 0.2};
    ev.image_max_w = 1280;
    Image a;
    REQUIRE(jpeg_decode(*annotate(raw, ev), a));
    CHECK(a.w == 1280);
    CHECK(a.h == 720);
    ev.image_max_w.reset();
    REQUIRE(jpeg_decode(*annotate(raw, ev), a));
    CHECK(a.w == 1920);
    CHECK(a.h == 1080);
    Image pc;
    REQUIRE(jpeg_decode(*plate_crop(raw, BBox{0.45, 0.5, 0.05, 0.03}), pc));
    CHECK(pc.w >= 320);
}

TEST_CASE("realign: bbox redrawn at the snapped frame, dropped when the track is gone") {
    std::string dir = tmpdir();
    Signal stop;
    FakeEngine eng(dir + "/s.jpg");
    std::optional<BBox> at;
    std::vector<TrackKey> asked;
    EventPipeline pipe(dir + "/spool", &eng, nocam, nullptr, stop, 2.0, 10.0, 200, 2000, 85,
                       [&](const std::string&, const std::vector<TrackKey>& k, long long) {
                           asked = k;
                           return at;
                       });
    eng.snap_ts = T0 + 2000;
    at = BBox{0.1, 0.1, 0.2, 0.3};
    std::string p = pipe.build(intrusion_event(), "ev-1");
    std::string text;
    read_file(p, text);
    CHECK(json::parse(text)["details"]["bbox"] == json{{"x", 0.1}, {"y", 0.1}, {"w", 0.2}, {"h", 0.3}});
    CHECK(asked == std::vector<TrackKey>{{"person", 17}});
    at.reset();  // not in the snapped frame, 2 s later: no box on the empty scene
    Event e2 = intrusion_event();
    e2.ts = T0 + 1;
    p = pipe.build(e2, "ev-2");
    read_file(p, text);
    CHECK(json::parse(text)["details"]["bbox"].is_null());
    CHECK(pipe.metrics()["realign"] == json{{"ok", 1}, {"track_not_in_frame", 1}});
    rm_rf(dir);
}

TEST_CASE("trim keeps the newest events") {
    std::string dir = tmpdir();
    Signal stop;
    EventPipeline pipe(dir, nullptr, nocam, nullptr, stop, 2.0, 10.0, 200, 3);
    for (int i = 0; i < 5; ++i) {
        Event e = intrusion_event();
        e.ts = T0 + i;
        pipe.build(e, "x");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto files = list_json(pipe.pending_dir);
    REQUIRE(files.size() == 3);
    CHECK(ends_with(files.back(), std::to_string(T0 + 4) + ".json"));
    CHECK(ends_with(files.front(), std::to_string(T0 + 2) + ".json"));
    rm_rf(dir);
}

// events.save_image off: the event is still created and sent with all its details, but no snap is requested, no JPEG
// is written to the spool and the payload carries no image / media (details.image.src = "off")
TEST_CASE("pipeline_image_off_no_snap_no_media") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, cam3, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    pipe.set_image_saving(false, 85);
    Event ev = intrusion_event();
    ev.crop = true;
    ev.face_jpg = make_jpeg(64, 64, {200, 100, 50});
    pipe.submit(ev);
    CHECK(eng.snaps.empty());  // no snap request to the engine
    auto item = pipe.pop_queued();
    REQUIRE(item);
    std::string path = pipe.build(item->first, item->second);
    CHECK(file_exists(path));
    CHECK(!file_exists(path.substr(0, path.size() - 5) + ".jpg"));
    CHECK(!file_exists(path.substr(0, path.size() - 5) + ".crop.jpg"));
    CHECK(!file_exists(dir + "/snap.jpg"));  // the engine was never asked to snap
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 1);
    CHECK(!sent[0].contains("image_base64"));
    CHECK(!sent[0].contains("media"));
    CHECK(sent[0]["details"]["image"]["src"] == "off");
    CHECK(sent[0]["details"]["image"]["off_by"] == "settings");  // the rule inherits the global setting
    CHECK(sent[0]["details"]["title"] == "Xâm nhập vùng cấm");
    CHECK(sent[0]["details"]["track_id"] == 17);
    CHECK(sent[0]["camera_code"] == "c3");
    CHECK(pipe.image_off == 1);
    CHECK(pipe.metrics()["images"]["off"] == 1);
    rm_rf(dir);
}

TEST_CASE("pipeline_image_rule_override") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, cam3, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    // global off, rule "always": the image is stored
    pipe.set_image_saving(false, 85);
    Event a = intrusion_event();
    a.save_image = true;
    pipe.submit(a);
    REQUIRE(eng.snaps.size() == 1);
    auto item = pipe.pop_queued();
    REQUIRE(item);
    pipe.build(item->first, item->second);
    // global on, rule "never": no snap; a best-moment shot taken earlier is released
    pipe.set_image_saving(true, 70);
    Event b = intrusion_event();
    b.ts = T0 + 1000;
    b.save_image = false;
    b.shot = "shot-3-12-person-17-1";
    pipe.submit(b);
    CHECK(eng.snaps.size() == 1);
    REQUIRE(eng.discarded.size() == 1);
    CHECK(eng.discarded[0] == "shot-3-12-person-17-1");
    item = pipe.pop_queued();
    REQUIRE(item);
    pipe.build(item->first, item->second);
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 2);
    CHECK(sent[0].contains("image_base64"));
    CHECK(sent[0]["details"]["image"]["src"] == "overview");
    CHECK(!sent[1].contains("image_base64"));
    CHECK(sent[1]["details"]["image"]["src"] == "off");
    CHECK(sent[1]["details"]["image"]["off_by"] == "rule");  // config.save_image = never on a box that saves images
    // the rule's config.save_image
    CHECK(parse_save_image("always") == std::optional<bool>(true));
    CHECK(parse_save_image("never") == std::optional<bool>(false));
    CHECK(!parse_save_image("inherit"));
    CHECK(!parse_save_image(json()));
    rm_rf(dir);
}

// Nx best shots (option A): an Nx camera in Nx mode (runtime config nx_best_shot) with image saving off still gets
// the object crop of its events, kept in RAM and uploaded as an ephemeral media item; the event stays image-off
namespace {
json nxcam(const std::string&) { return {{"code", "c3"}, {"nx_best_shot", true}}; }
json webcam_off_flag(const std::string&) { return {{"code", "c3"}, {"nx_best_shot", false}}; }
bool no_file_ending(const std::string& dir, const std::string& suffix) {
    std::unique_ptr<DIR, int (*)(DIR*)> d(opendir(dir.c_str()), &closedir);
    if (!d) return true;
    while (dirent* e = readdir(d.get()))
        if (ends_with(e->d_name, suffix)) return false;
    return true;
}
}  // namespace

TEST_CASE("nx_best_shot: flagged camera, image off -> snap, crop only, uploaded ephemeral, nothing on disk") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg", 1920, 1080);
    EventPipeline pipe(dir + "/spool", &eng, nxcam, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    pipe.set_image_saving(false, 85);
    pipe.set_image_mode("overview", 320);
    Event ev = intrusion_event();
    pipe.submit(ev);
    REQUIRE(eng.snaps.size() == 1);  // the snapshot is requested although the image is off
    auto item = pipe.pop_queued();
    REQUIRE(item);
    CHECK(item->first.best_shot);
    std::string path = pipe.build(item->first, item->second);
    std::string stem = path.substr(0, path.size() - 5);
    CHECK(!file_exists(stem + ".jpg"));  // no annotated frame, nothing spooled but the JSON
    CHECK(!file_exists(stem + ".crop.jpg"));
    CHECK(no_file_ending(pipe.pending_dir, ".jpg"));
    const std::string name = safe_name(source_event_id(ev));
    REQUIRE(pipe.pending_best_shot(name));
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 1);
    CHECK(!sent[0].contains("image_base64"));
    CHECK(sent[0]["details"]["image"] == json{{"src", "off"}, {"off_by", "settings"}});  // exactly an image-off event
    CHECK(sent[0]["details"]["bbox"] == ev.bbox->to_json());     // its own box, not the realigned crop box
    REQUIRE(sent[0]["media"].size() == 1);
    const json& m = sent[0]["media"][0];
    CHECK(m["ephemeral"] == true);
    CHECK(m["media_type"] == "crop");
    CHECK(m["label"] == "best_shot");
    Image crop;
    REQUIRE(jpeg_decode(b64decode(m["content_base64"].get<std::string>()), crop));
    CHECK(std::max(crop.w, crop.h) <= 320);  // crop_max_side
    CHECK(crop.h > crop.w);                  // the person box (portrait), not the frame
    CHECK(!pipe.pending_best_shot(name));    // released after the upload
    CHECK(no_file_ending(pipe.sent_dir, ".jpg"));
    CHECK(pipe.best_shots == 1);
    CHECK(pipe.image_off == 1);
    CHECK(pipe.metrics()["images"]["best_shot:snap_crop"] == 1);
    rm_rf(dir);
}

TEST_CASE("nx_best_shot: face event uses the face shot, no snapshot") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, nxcam, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
    pipe.set_image_saving(false, 85);
    Event ev = intrusion_event();
    ev.event_type = "face";
    ev.face_jpg = make_jpeg(200, 260, {200, 100, 50});
    ev.shot = "shot-x";
    pipe.submit(ev);
    CHECK(eng.snaps.empty());
    REQUIRE(eng.discarded == std::vector<std::string>{"shot-x"});
    auto item = pipe.pop_queued();
    REQUIRE(item);
    CHECK(item->second.empty());
    pipe.build(item->first, item->second);
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == 1);
    REQUIRE(sent[0]["media"].size() == 1);
    Image crop;
    REQUIRE(jpeg_decode(b64decode(sent[0]["media"][0]["content_base64"].get<std::string>()), crop));
    CHECK(crop.w == 200);
    CHECK(crop.h == 260);
    CHECK(pipe.metrics()["images"]["best_shot:face_shot"] == 1);
    rm_rf(dir);
}

TEST_CASE("nx_best_shot: unflagged camera / scene event, image off -> unchanged (no snap, no media)") {
    for (auto info : {cam3, webcam_off_flag}) {
        std::string dir = tmpdir();
        std::vector<json> sent;
        Signal stop;
        FakeEngine eng(dir + "/snap.jpg");
        EventPipeline pipe(dir + "/spool", &eng, info, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop);
        pipe.set_image_saving(false, 85);
        Event ev = intrusion_event();
        ev.face_jpg = make_jpeg(64, 64, {1, 2, 3});
        pipe.submit(ev);
        CHECK(eng.snaps.empty());
        auto item = pipe.pop_queued();
        REQUIRE(item);
        CHECK(!item->first.best_shot);
        CHECK(!item->first.face_jpg);
        pipe.build(item->first, item->second);
        CHECK(pipe.upload_pending());
        REQUIRE(sent.size() == 1);
        CHECK(!sent[0].contains("media"));
        CHECK(!sent[0].contains("image_base64"));
        CHECK(pipe.best_shots == 0);
        CHECK(pipe.metrics()["images"] == json{{"off", 1}});
        rm_rf(dir);
    }
    // a scene event (no box, no track) on an Nx camera: nothing to crop, no snapshot
    std::string dir = tmpdir();
    Signal stop;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, nxcam, nullptr, stop);
    pipe.set_image_saving(false, 85);
    Event scene = intrusion_event();
    scene.bbox.reset();
    scene.track.reset();
    pipe.submit(scene);
    CHECK(eng.snaps.empty());
    auto item = pipe.pop_queued();
    REQUIRE(item);
    CHECK(!item->first.best_shot);
    rm_rf(dir);
}

TEST_CASE("nx_best_shot: image saving on -> exactly the stored images of before, nothing ephemeral") {
    std::vector<json> out[2];
    int i = 0;
    for (auto info : {cam3, nxcam}) {
        std::string dir = tmpdir();
        Signal stop;
        FakeEngine eng(dir + "/snap.jpg");
        EventPipeline pipe(dir + "/spool", &eng, info, aiboxd_send([&](const json& p) { out[i].push_back(p); }), stop);
        Event ev = intrusion_event();
        ev.crop = true;
        pipe.submit(ev);
        CHECK(eng.snaps.size() == 1);
        auto item = pipe.pop_queued();
        REQUIRE(item);
        CHECK(!item->first.best_shot);
        pipe.build(item->first, item->second);
        CHECK(pipe.upload_pending());
        REQUIRE(out[i].size() == 1);
        CHECK(out[i][0].contains("image_base64"));
        REQUIRE(out[i][0]["media"].size() == 1);
        CHECK(!out[i][0]["media"][0].contains("ephemeral"));
        CHECK(out[i][0]["media"][0]["label"] == "face_crop");
        CHECK(pipe.best_shots == 0);
        rm_rf(dir);
        i++;
    }
    CHECK(out[0][0] == out[1][0]);  // byte-for-byte the same upload
}

TEST_CASE("nx_best_shot: API down -> kept in RAM only, bounded, sent with the retry") {
    std::string dir = tmpdir();
    Signal stop;
    bool down = true;
    std::vector<json> sent;
    FakeEngine eng(dir + "/snap.jpg");
    EventPipeline pipe(dir + "/spool", &eng, nxcam,
                       aiboxd_send([&](const json& p) {
                           if (down) {
                               stop.set();  // the retry wait returns at once
                               throw ApiError("down", 503);
                           }
                           sent.push_back(p);
                       }),
                       stop);
    pipe.set_image_saving(false, 85);
    const size_t n = EventPipeline::BEST_SHOT_MAX + 3;
    for (size_t k = 0; k < n; ++k) {
        Event ev = intrusion_event();
        ev.ts = T0 + static_cast<long long>(k);
        pipe.submit(ev);
        auto item = pipe.pop_queued();
        REQUIRE(item);
        pipe.build(item->first, item->second);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(pipe.upload_pending() == false);
    CHECK(no_file_ending(pipe.pending_dir, ".jpg"));  // never spooled to disk
    CHECK(pipe.best_shot_dropped == 3);                // the oldest went first
    Event first = intrusion_event();
    CHECK(!pipe.pending_best_shot(safe_name(source_event_id(first))));
    down = false;
    stop.clear();
    CHECK(pipe.upload_pending());
    REQUIRE(sent.size() == n);
    CHECK(!sent[0].contains("media"));  // dropped: the event still goes, without a best shot
    CHECK(sent[n - 1]["media"][0]["ephemeral"] == true);
    rm_rf(dir);
}
