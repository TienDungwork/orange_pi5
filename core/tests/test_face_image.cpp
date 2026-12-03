// 2026-10-23 face event images (pi6 customer site, 22/10): with events.image = person_crop, 46 of 495 face events
// stored the FULL frame and ~5 % a crop of background / an edge sliver. The snapshot is the newest frame when the
// event is built - 0.7..2 s after the face that decided (1 s best-face window + face_det / face_emb + the held / gone
// path of F3) - and realign either found no box (track gone -> bbox dropped -> annotated overview) or the box of a
// person already leaving the frame. Fix: the engine sends the head crop of every face_emb ("jpg"); the face rules keep
// the crop of each identity's best vote; the event image is that crop.
#include <memory>

#include "annotate.hpp"
#include "events.hpp"
#include "helpers.hpp"
#include "image.hpp"

using namespace t;

namespace {

std::string jpeg_of(int w, int h, Rgb c) { return jpeg_encode(Image(w, h, c), 92); }

Obj hbox(int track, double x, double y = 0.5, bool held = false) { return person(track, x, y, 0.04, 0.08, 0.9, held, "head"); }

Attr hface(int track, const std::vector<double>& v, long long ts, const std::optional<std::string>& jpg = std::nullopt) {
    Attr a = face(track, v, ts, 0.9, "head");
    a.jpg = jpg;
    return a;
}

// snapshot = the newest frame (grey); the face shot (green) is what the engine embedded
class SnapEngine : public IEngine {
public:
    SnapEngine(std::string path, int w, int h) : path_(std::move(path)), w_(w), h_(h) {}
    std::optional<long long> snap_ts;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string&) override {}
    std::optional<Snap> wait_snap(const std::string& req, double) override {
        write_file(path_, jpeg_of(w_, h_, {128, 128, 128}));
        Snap s;
        s.req = req;
        s.ok = true;
        s.path = path_;
        s.ts = snap_ts;
        return s;
    }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }

private:
    std::string path_;
    int w_, h_;
};

struct Built {
    json payload;
    Image img;
    std::optional<Image> crop;
};

Built build_one(EventPipeline& pipe, const Event& ev, std::vector<json>& sent) {
    sent.clear();
    pipe.build(ev, "ev");
    pipe.upload_pending();
    REQUIRE(sent.size() == 1);
    Built b;
    b.payload = sent[0];
    REQUIRE(jpeg_decode(b64decode(sent[0]["image_base64"].get<std::string>()), b.img));
    if (sent[0].contains("media")) {
        Image c;
        REQUIRE(jpeg_decode(b64decode(sent[0]["media"][0]["content_base64"].get<std::string>()), c));
        b.crop = c;
    }
    return b;
}

bool greenish(const Image& im) {
    Rgb p = im.get(im.w / 2, im.h * 3 / 4);  // below the label
    return p.g > 150 && p.r < 90 && p.b < 90;
}

// a head walks right for 1 s (T0..T0+900), the 1 s window's best face is at T0+300, the decision comes when the track
// is gone; the snapshot is T0+2200
struct Site {
    std::shared_ptr<CameraRules> rs;
    FaceRecognition* rule = nullptr;
    explicit Site(json cfg = {{"alert_on", "all"}}) {
        auto r = std::make_shared<FaceRecognition>(
            json{{"id", 17}, {"camera_id", 3}, {"type", "face_recognition"}, {"config", cfg}}, ctx_rules());
        rule = r.get();
        rs = std::make_shared<CameraRules>("3", std::vector<std::shared_ptr<Rule>>{r});
    }
    void walk(int track) {
        for (int i = 0; i < 10; ++i) {
            Boxes b;
            b.cam = "3";
            b.ts = T0 + 100 * i;
            b.objs = {hbox(track, 0.2 + 0.05 * i)};
            rs->on_boxes(b);
        }
        for (int i = 10; i < 14; ++i) {  // held (coasting), then gone
            Boxes b;
            b.cam = "3";
            b.ts = T0 + 100 * i;
            if (i < 12) b.objs = {hbox(track, 0.65, 0.5, true)};
            rs->on_boxes(b);
        }
    }
    EventPipeline::BoxAt box_at() {
        auto r = rs;
        return [r](const std::string&, const std::vector<TrackKey>& k, long long ts) { return r->box_at(k, ts); };
    }
};

}  // namespace

TEST_CASE("face image: engine attr jpg is decoded and kept out of raw") {
    std::string jpg = jpeg_of(40, 50, {0, 200, 0});
    json line = {{"t", "attr"}, {"cam", "3"}, {"track", 5}, {"cls", "head"}, {"kind", "face_emb"}, {"ts", T0},
                 {"vec", unit(1)}, {"jpg", b64encode(jpg)}};
    auto m = parse_line(line.dump());
    REQUIRE(m);
    const auto* a = std::get_if<Attr>(&*m);
    REQUIRE(a);
    REQUIRE(a->jpg);
    CHECK(*a->jpg == jpg);
    CHECK(!a->raw.contains("jpg"));
    CHECK(!a->raw.contains("vec"));
    line.erase("jpg");  // older engine
    m = parse_line(line.dump());
    CHECK(!std::get<Attr>(*m).jpg);
}

TEST_CASE("face image: the event carries the crop of the deciding identity's best face") {
    auto r = mk<FaceRecognition>({{"alert_on", "all"}, {"min_votes", 3}, {"head_fast_margin", 0.5}}, 1, ctx_rules());
    run_frames(*r, {{hbox(5, 0.5)}});
    // two clear-ish votes for A (best similarity = the second), a stranger vote between: no single-vote decision
    auto a_far = add(unit(1), unit(51), 0.6), a_near = add(unit(1), unit(51), 0.2);
    CHECK(r->attr(hface(5, a_far, T0 + 100, std::string("far")), T0 + 100).empty());
    CHECK(r->attr(hface(5, unit(52), T0 + 1100, std::string("stranger")), T0 + 1100).empty());
    auto ev = r->attr(hface(5, a_near, T0 + 2100, std::string("near")), T0 + 2100);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["status"] == "known");
    REQUIRE(ev[0].face_jpg);
    CHECK(*ev[0].face_jpg == "near");
    CHECK(ev[0].face_ts == T0 + 2100);
    // no crop from the engine (older engine): no shot
    auto r2 = mk<FaceRecognition>({{"alert_on", "all"}}, 1, ctx_rules());
    run_frames(*r2, {{hbox(6, 0.5)}});
    auto e2 = r2->attr(hface(6, unit(1), T0), T0);
    REQUIRE(e2.size() == 1);
    CHECK(!e2[0].face_jpg);
    r2->reset();
    CHECK(r2->shots.empty());
}

TEST_CASE("face image bug (22/10): track gone at the snapshot -> person_crop stored the full frame") {
    std::string dir = tmpdir();
    Site site;
    site.walk(5);
    // the best face of the window (T0+300) decides when the track is already gone
    auto ev = site.rs->on_attr(hface(5, unit(1), T0 + 300));
    REQUIRE(ev.size() == 1);
    CHECK(!ev[0].face_jpg);  // older engine: no crop
    std::vector<json> sent;
    Signal stop;
    SnapEngine eng(dir + "/s.jpg", 2688, 1520);
    eng.snap_ts = T0 + 2200;
    EventPipeline pipe(dir + "/spool", &eng, nullptr, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop, 2.0, 10.0, 200,
                       2000, 85, site.box_at());
    pipe.set_image_mode("person_crop", 480);
    auto b = build_one(pipe, ev[0], sent);
    // no crop possible: the full frame, but no longer silently
    CHECK(b.img.w == 2688);
    CHECK(b.payload["details"]["image"]["src"] == "overview_fallback");
    CHECK(b.payload["details"]["image"]["snap_ts"] == T0 + 2200);
    CHECK(pipe.crop_fallback == 1);
    CHECK(pipe.metrics()["images"] == json{{"overview_fallback", 1}});
    CHECK(pipe.metrics()["realign"] == json{{"track_not_in_frame", 1}});
    rm_rf(dir);
}

TEST_CASE("face image fix: track gone / held at the snapshot -> the face shot is the person_crop image") {
    std::string dir = tmpdir();
    Site site;
    site.walk(5);
    std::string shot = jpeg_of(120, 140, {0, 220, 0});
    auto ev = site.rs->on_attr(hface(5, unit(1), T0 + 300, shot));
    REQUIRE(ev.size() == 1);
    REQUIRE(ev[0].face_jpg);
    CHECK(ev[0].face_ts == T0 + 300);
    std::vector<json> sent;
    Signal stop;
    for (int snap_w : {1920, 2688, 3840}) {  // decoded-frame bound 1920x1080 / native 2688x1520 / 4K wrapper
        SnapEngine eng(dir + "/s.jpg", snap_w, snap_w * 9 / 16);
        eng.snap_ts = T0 + 2200;
        EventPipeline pipe(dir + "/spool-" + std::to_string(snap_w), &eng, nullptr,
                           aiboxd_send([&](const json& p) { sent.push_back(p); }), stop, 2.0, 10.0, 200, 2000, 85, site.box_at());
        pipe.set_image_mode("person_crop", 480);
        auto b = build_one(pipe, ev[0], sent);
        CHECK(b.img.w == 120);  // the engine's crop, whatever the snapshot size
        CHECK(b.img.h == 140);
        CHECK(greenish(b.img));
        CHECK(!b.crop);  // person_crop: one image only
        const json& im = b.payload["details"]["image"];
        CHECK(im["src"] == "face_shot");
        CHECK(im["face_ts"] == T0 + 300);
        // metadata box = the head box of the face's frame (T0+300: x centre 0.35), not the held one at 0.65
        const json& bb = b.payload["details"]["bbox"];
        CHECK(bb["x"].get<double>() == doctest::Approx(0.35 - 0.02));
        CHECK(pipe.crop_fallback == 0);
        CHECK(pipe.metrics()["images"] == json{{"face_shot", 1}});
    }
    rm_rf(dir);
}

TEST_CASE("face image fix: person leaving at the frame edge -> no edge sliver of the snapshot") {
    std::string dir = tmpdir();
    std::vector<json> sent;
    Signal stop;
    SnapEngine eng(dir + "/s.jpg", 2688, 1520);
    eng.snap_ts = T0 + 1500;
    // 21:46:03 Dahua 102: realigned box x 0.9805 w 0.0195 -> a 61x248 sliver of the frame edge
    BBox edge{0.9805, 0.5146, 0.0195, 0.141};
    EventPipeline pipe(dir + "/spool", &eng, nullptr, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop, 2.0, 10.0, 200,
                       2000, 85, [&](const std::string&, const std::vector<TrackKey>&, long long ts) -> std::optional<BBox> {
                           if (ts == T0 + 1500) return edge;
                           return BBox{0.6, 0.5, 0.04, 0.09};
                       });
    pipe.set_image_mode("person_crop", 480);
    Event ev;
    ev.rule_id = 17;
    ev.rule_type = "face_recognition";
    ev.event_type = "face";
    ev.title = "Nhân viên: A";
    ev.camera_id = "3";
    ev.ts = T0;
    ev.cls = "head";
    ev.track = 22;
    ev.bbox = BBox{0.6, 0.5, 0.04, 0.09};
    ev.label = "A";
    ev.crop = true;
    auto old = build_one(pipe, ev, sent);  // no shot: the snapshot crop (the old behaviour, kept as the fallback)
    CHECK(old.payload["details"]["image"]["src"] == "snap_crop");
    CHECK(old.img.w < old.img.h / 3);  // the sliver
    ev.face_jpg = jpeg_of(150, 150, {0, 220, 0});
    ev.face_ts = T0;
    auto fixed = build_one(pipe, ev, sent);
    CHECK(fixed.payload["details"]["image"]["src"] == "face_shot");
    CHECK(fixed.img.w == 150);
    CHECK(greenish(fixed.img));
    rm_rf(dir);
}

TEST_CASE("face image: overview mode keeps the snapshot, face_crop media is the face shot") {
    std::string dir = tmpdir();
    Site site;
    site.walk(5);
    std::string shot = jpeg_of(300, 300, {0, 220, 0});
    auto ev = site.rs->on_attr(hface(5, unit(1), T0 + 300, shot));
    REQUIRE(ev.size() == 1);
    std::vector<json> sent;
    Signal stop;
    SnapEngine eng(dir + "/s.jpg", 1920, 1080);
    eng.snap_ts = T0 + 2200;
    EventPipeline pipe(dir + "/spool", &eng, nullptr, aiboxd_send([&](const json& p) { sent.push_back(p); }), stop, 2.0, 10.0, 200,
                       2000, 85, site.box_at());
    auto b = build_one(pipe, ev[0], sent);
    CHECK(b.img.w == 1920);
    CHECK(b.payload["details"]["image"]["src"] == "overview");
    CHECK(b.payload["details"]["bbox"].is_null());  // gone at the snapshot: no box on the empty scene
    REQUIRE(b.crop);
    CHECK(b.crop->w == 256);  // the shot, at most 256 px
    CHECK(greenish(*b.crop));
    CHECK(b.payload["media"][0]["label"] == "face_crop");
    rm_rf(dir);
}

TEST_CASE("face image: head_crop of a head box keeps the whole head") {
    // a 2688x1520 frame with a red head at the box; the person-box rule ("top 40 %") cut a head box in half
    Image fr(2688, 1520, {128, 128, 128});
    BBox hb{0.5, 0.4, 0.036, 0.084};  // ~97x128 px, the size of the 22/10 heads
    int x0 = static_cast<int>(hb.x * 2688), y0 = static_cast<int>(hb.y * 1520);
    int x1 = static_cast<int>((hb.x + hb.w) * 2688), y1 = static_cast<int>((hb.y + hb.h) * 1520);
    fill_rect(fr, x0, y0, x1, y1, {220, 0, 0});
    std::string jpg = jpeg_encode(fr, 92);
    Image old_c, new_c;
    REQUIRE(jpeg_decode(*head_crop(jpg, hb), old_c));
    REQUIRE(jpeg_decode(*head_crop(jpg, hb, 88, 256, true), new_c));
    CHECK(old_c.h < old_c.w);       // the top of the head only
    CHECK(new_c.h > new_c.w);       // the whole head (portrait) with a margin
    Rgb bottom = new_c.get(new_c.w / 2, new_c.h * 3 / 4);  // the lower half of the head is in the crop
    CHECK(bottom.r > 150);
    Rgb edge = new_c.get(2, 2);  // margin around it
    CHECK(edge.r < 160);
}
