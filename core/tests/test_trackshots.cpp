// Nx best shots of every displayed track (trackshots.hpp): best-moment selection, bounds, event tracks skipped, the
// crop posted when the track ends; and the Core wiring (nx_best_shot cameras only).
#include <algorithm>
#include <cmath>

#include "core.hpp"
#include "helpers.hpp"
#include "image.hpp"
#include "trackshots.hpp"

using namespace t;

namespace {

class SnapEngine : public IEngine {
public:
    std::vector<std::string> snaps, discarded;
    std::map<std::string, Snap> ready;  // wait_snap results by req
    std::map<std::string, json> cams;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>& c) override { cams = c; }
    std::set<std::string> camera_ids() override {
        std::set<std::string> o;
        for (const auto& [k, _] : cams) o.insert(k);
        return o;
    }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string& req) override { snaps.push_back(req); }
    std::optional<Snap> wait_snap(const std::string& req, double) override {
        auto it = ready.find(req);
        if (it == ready.end()) return std::nullopt;
        return it->second;
    }
    void discard_snap(const std::string& req) override { discarded.push_back(req); }
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
    bool was_discarded(const std::string& req) const {
        return std::find(discarded.begin(), discarded.end(), req) != discarded.end();
    }
};

struct ShotRig {
    Signal stop;
    SnapEngine eng;
    std::vector<json> sent;
    bool fail = false;
    std::optional<BBox> box;  // box_at answer
    std::unique_ptr<TrackShots> ts;
    ShotRig() {
        ts = std::make_unique<TrackShots>(
            &eng,
            [this](const json& item) {
                if (fail) throw std::runtime_error("api down");
                sent.push_back(item);
            },
            [this](const std::string&, const std::vector<TrackKey>&, long long) { return box; },
            [] { return std::make_pair(480, 88); }, stop);
    }
    // one frame of `cam` at T0 + ms with these displayed boxes
    void frame(long long ms, const std::vector<Obj>& objs, const std::string& cam = "3") {
        std::vector<const Obj*> shown;
        for (const auto& o : objs) shown.push_back(&o);
        ts->observe(cam, T0 + ms, shown, static_cast<double>(ms) / 1000.0);
    }
    long long metric(const char* k) const { return ts->metrics().value(k, 0LL); }
};

Obj car(int track, double w, double conf = 0.9, double x = 0.5) { return person(track, x, 0.5, w, w, conf, false, "car"); }

}  // namespace

TEST_CASE("track shots: score = conf x area, cut-off boxes penalised, predictions / bad values score 0") {
    CHECK(TrackShots::score(car(1, 0.2)) == doctest::Approx(0.9 * 0.04));
    CHECK(TrackShots::score(car(1, 0.4)) > TrackShots::score(car(1, 0.2)));
    CHECK(TrackShots::score(car(1, 0.2, 0.5)) < TrackShots::score(car(1, 0.2, 0.9)));
    // touching the left edge: half
    CHECK(TrackShots::score(car(1, 0.2, 0.9, 0.1)) == doctest::Approx(0.9 * 0.04 * TrackShots::EDGE_PENALTY));
    CHECK(TrackShots::score(car(1, 0.0)) == 0.0);
    CHECK(TrackShots::score(car(1, 0.2, 0.0)) == 0.0);
    CHECK(TrackShots::score(car(1, 0.2, std::nan(""))) == 0.0);
}

TEST_CASE("track shots: a snap at first sight, then only for a clearly better moment, bounded per track") {
    ShotRig r;
    r.frame(0, {car(7, 0.10)});
    REQUIRE(r.eng.snaps.size() == 1);
    CHECK(r.eng.snaps[0].rfind("shot-nx-3-car-7-", 0) == 0);  // swept from the snap dir like the plate shots
    CHECK(r.ts->held() == 1);
    r.frame(100, {car(7, 0.11)});  // 1.21x: not enough
    r.frame(200, {car(7, 0.20)});  // 4x but 200 ms after the snap
    CHECK(r.eng.snaps.size() == 1);
    r.frame(300, {car(7, 0.20)});  // 4x, 300 ms: the better moment replaces the first snap
    REQUIRE(r.eng.snaps.size() == 2);
    CHECK(r.eng.was_discarded(r.eng.snaps[0]));
    CHECK(r.ts->held() == 1);
    r.frame(450, {car(7, 0.22)});  // 1.21x of the held one
    CHECK(r.eng.snaps.size() == 2);
    CHECK(!r.ts->pop_job());
    r.frame(600, {car(7, 0.22)});  // displayed LIVE_MS: the held snap goes out (live shot)
    CHECK(r.eng.snaps.size() == 2);
    CHECK(r.metric("live") == 1);
    r.frame(900, {car(7, 0.30)});   // clearly better than the sent one: a new snap
    r.frame(1200, {car(7, 0.40)});  // MAX_SNAPS reached
    CHECK(r.eng.snaps.size() == static_cast<size_t>(TrackShots::MAX_SNAPS));
    CHECK(r.ts->held() == 2);  // the queued live shot + the better snap
    CHECK(r.metric("live") == 1);
    // held boxes (tracker predictions) keep the track alive but are never snapped
    Obj held = car(8, 0.3);
    held.held = true;
    r.frame(1300, {car(7, 0.4), held});
    CHECK(r.eng.snaps.size() == static_cast<size_t>(TrackShots::MAX_SNAPS));
    CHECK(r.ts->tracks() == 2);
}

TEST_CASE("track shots: the track ends (not displayed for GONE_MS): its best snap is cropped and posted") {
    ShotRig r;
    r.frame(0, {car(7, 0.1)});
    r.frame(400, {car(7, 0.3)});
    REQUIRE(r.eng.snaps.size() == 2);
    const std::string best = r.eng.snaps[1];
    r.frame(1000, {});
    r.frame(400 + TrackShots::GONE_MS - 1, {});
    CHECK(!r.ts->pop_job());
    r.frame(400 + TrackShots::GONE_MS, {});
    auto job = r.ts->pop_job();
    REQUIRE(job);
    CHECK(job->req == best);
    CHECK(job->key == TrackKey{"car", 7});
    CHECK(job->ts == T0 + 400);
    CHECK(r.ts->held() == 1);  // until the worker took the snap
    CHECK(!r.eng.was_discarded(best));
    // the snap: a frame 40 ms after the scored one; the box history knows the track there
    std::string dir = tmpdir();
    std::string path = dir + "/" + best + ".jpg";
    write_file(path, jpeg_encode(Image(640, 360, Rgb{40, 90, 160}), 90));
    r.eng.ready[best] = Snap{best, true, path, std::nullopt, T0 + 440};
    r.box = BBox{0.3, 0.3, 0.3, 0.3};
    CHECK(r.ts->build(*job));
    CHECK(r.ts->held() == 0);
    CHECK(!file_exists(path));  // the snap file is consumed
    REQUIRE(r.sent.size() == 1);
    const json& it = r.sent[0];
    CHECK(it["camera_id"] == 3);
    CHECK(it["track_id"] == 7);
    CHECK(it["cls"] == "car");
    CHECK(it["ts"] == T0 + 440);
    CHECK(it["bbox"] == json{{"x", 0.3}, {"y", 0.3}, {"w", 0.3}, {"h", 0.3}});
    CHECK(it["conf"] == 0.9);
    Image crop;
    REQUIRE(jpeg_decode(b64decode(it["image_base64"].get<std::string>()), crop));
    CHECK(std::max(crop.w, crop.h) <= 480);
    CHECK(r.metric("sent") == 1);
    // a track re-found under the same id is not shot again
    r.frame(3000, {car(7, 0.5)});
    CHECK(r.eng.snaps.size() == 2);
    // a finished track is forgotten after DONE_KEEP_MS
    r.frame(3000 + TrackShots::DONE_KEEP_MS, {});
    CHECK(r.ts->tracks() == 0);
    rm_rf(dir);
}

TEST_CASE("track shots: live shot while displayed; at the end only a clearly better snap is sent again") {
    ShotRig r;
    // no better moment after the live shot: the end sends nothing more (and is not "unsnapped")
    r.frame(0, {car(1, 0.2)});
    r.frame(TrackShots::LIVE_MS - 1, {car(1, 0.2)});
    CHECK(!r.ts->pop_job());
    r.frame(TrackShots::LIVE_MS, {car(1, 0.2)});
    auto live = r.ts->pop_job();
    REQUIRE(live);
    CHECK(live->req == r.eng.snaps[0]);
    r.frame(TrackShots::LIVE_MS + 100, {car(1, 0.21)});
    r.frame(TrackShots::LIVE_MS + 100 + TrackShots::GONE_MS, {});
    CHECK(!r.ts->pop_job());
    CHECK(r.metric("unsnapped") == 0);
    // a clearly better moment after it: sent when the track ends
    r.frame(10000, {car(2, 0.1)});
    r.frame(10000 + TrackShots::LIVE_MS, {car(2, 0.1)});
    REQUIRE(r.ts->pop_job());
    r.frame(10000 + TrackShots::LIVE_MS + 300, {car(2, 0.3)});
    r.frame(10000 + TrackShots::LIVE_MS + 300 + TrackShots::GONE_MS, {});
    auto final_shot = r.ts->pop_job();
    REQUIRE(final_shot);
    CHECK(final_shot->req == r.eng.snaps.back());
    CHECK(r.metric("live") == 2);
    // a short track (gone before LIVE_MS): sent when it ends, as before
    r.frame(20000, {car(3, 0.2)});
    r.frame(20000 + TrackShots::GONE_MS, {});
    REQUIRE(r.ts->pop_job());
    CHECK(r.metric("live") == 2);
}

TEST_CASE("track shots: box realignment fallback, no snap / no box / post failure are counted") {
    ShotRig r;
    std::string dir = tmpdir();
    auto job_with_snap = [&](int track, std::optional<long long> snap_ts) {
        r.frame(0, {car(track, 0.2)});
        r.frame(TrackShots::GONE_MS, {});
        auto job = r.ts->pop_job();
        REQUIRE(job);
        std::string path = dir + "/" + job->req + ".jpg";
        write_file(path, jpeg_encode(Image(320, 180, Rgb{10, 10, 10}), 90));
        r.eng.ready[job->req] = Snap{job->req, true, path, std::nullopt, snap_ts};
        return *job;
    };
    // no history at the snap's frame, but the snap is the scored frame: the scored box
    CHECK(r.ts->build(job_with_snap(1, T0)));
    CHECK(r.metric("box_fallback") == 1);
    CHECK(r.sent.back()["bbox"]["w"] == doctest::Approx(0.2));
    // the snap is far from the scored frame and the history does not know it: no crop of the wrong place
    CHECK(!r.ts->build(job_with_snap(2, T0 + 5000)));
    CHECK(r.metric("no_box") == 1);
    // the engine lost the snap
    r.frame(0, {car(3, 0.2)});
    r.frame(TrackShots::GONE_MS, {});
    auto lost = r.ts->pop_job();
    REQUIRE(lost);
    CHECK(!r.ts->build(*lost));
    CHECK(r.metric("no_snap") == 1);
    // aiboxd down: dropped, counted (no retry, no spool)
    r.fail = true;
    CHECK(!r.ts->build(job_with_snap(4, T0)));
    CHECK(r.metric("failed") == 1);
    CHECK(r.ts->held() == 0);
    rm_rf(dir);
}

TEST_CASE("track shots: tracks of an event are skipped (its best shot is the event's)") {
    ShotRig r;
    r.frame(0, {car(7, 0.2), car(8, 0.2)});
    REQUIRE(r.eng.snaps.size() == 2);
    // the plate event of vehicle 7, linked to track 9 (an ID switch)
    r.ts->covered("3", {{"car", 7}, {"car", 9}}, T0 + 100);
    CHECK(r.eng.was_discarded(r.eng.snaps[0]));
    CHECK(r.ts->held() == 1);
    r.frame(400, {car(7, 0.5), car(8, 0.2), car(9, 0.5)});  // no snap for 7 / 9 any more
    CHECK(r.eng.snaps.size() == 2);
    r.frame(400 + TrackShots::GONE_MS, {});
    auto job = r.ts->pop_job();
    REQUIRE(job);
    CHECK(job->key.track == 8);
    CHECK(!r.ts->pop_job());
    CHECK(r.metric("covered") == 2);
}

TEST_CASE("track shots: memory bounds - snaps held, tracks per camera, queue") {
    ShotRig r;
    std::vector<Obj> many;
    for (int i = 0; i < static_cast<int>(TrackShots::MAX_HELD) + 5; ++i) many.push_back(car(100 + i, 0.05));
    r.frame(0, many);
    CHECK(r.eng.snaps.size() == TrackShots::MAX_HELD);
    CHECK(r.ts->held() == TrackShots::MAX_HELD);
    CHECK(r.metric("snap_cap") == 5);
    // a better moment of a track holding a snap still replaces it at the cap
    many[0] = car(100, 0.2);
    r.frame(400, many);
    CHECK(r.eng.snaps.size() == TrackShots::MAX_HELD + 1);
    CHECK(r.ts->held() == TrackShots::MAX_HELD);
    // tracks per camera: a new track needs a finished one to forget
    ShotRig r2;
    std::vector<Obj> crowd;
    for (int i = 0; i < static_cast<int>(TrackShots::MAX_TRACKS) + 10; ++i) crowd.push_back(car(1000 + i, 0.01, 0.9, 0.5));
    r2.frame(0, crowd);
    CHECK(r2.ts->tracks() == TrackShots::MAX_TRACKS);
    CHECK(r2.metric("tracks_full") == 10);
    // queue: finished tracks beyond QUEUE_MAX are dropped and their snaps released
    r.frame(400 + TrackShots::GONE_MS, {});
    size_t jobs = 0;
    while (r.ts->pop_job()) ++jobs;
    CHECK(jobs == TrackShots::MAX_HELD);  // the capped tracks never held a snap: nothing to send
    CHECK(r.metric("dropped") == 0);
    CHECK(r.ts->held() == TrackShots::MAX_HELD);  // until built
}

TEST_CASE("track shots: parked tracks are sent after MAX_WAIT_MS; stale / removed cameras release their snaps") {
    ShotRig r;
    r.frame(0, {car(5, 0.2)});
    r.frame(600, {car(5, 0.2)});
    REQUIRE(r.ts->pop_job());  // the live shot
    r.frame(TrackShots::MAX_WAIT_MS - 100, {car(5, 0.5)});  // a clearly better moment: held
    CHECK(!r.ts->pop_job());
    r.frame(TrackShots::MAX_WAIT_MS, {car(5, 0.5)});
    REQUIRE(r.ts->pop_job());
    CHECK(r.metric("early") == 1);
    r.frame(TrackShots::MAX_WAIT_MS + 1000, {car(5, 0.9)});  // still displayed: no further shot
    CHECK(r.eng.snaps.size() == 2);

    // a camera that stops sending frames: its tracks end at the sweep
    r.frame(0, {car(6, 0.2)}, "4");
    r.ts->sweep(TrackShots::STALE_S - 0.1);
    CHECK(!r.ts->pop_job());
    r.ts->sweep(1000.0);
    auto job = r.ts->pop_job();
    REQUIRE(job);
    CHECK(job->cam == "4");

    // a camera dropped from the config / no longer Nx: snaps discarded, state gone
    r.frame(0, {car(1, 0.2)}, "5");
    r.frame(0, {car(2, 0.2)}, "6");
    const size_t before = r.eng.discarded.size();
    r.ts->retain({"6"});
    CHECK(r.eng.discarded.size() == before + 1);
    CHECK(r.eng.was_discarded(r.eng.snaps[r.eng.snaps.size() - 2]));
    r.frame(1, {car(2, 0.2)}, "6");
    r.ts->retain({});
    CHECK(r.ts->tracks() == 0);
}

namespace {

class NxApi : public IApi {
public:
    json cfg;
    json get_config() override { return cfg; }
    void post_status(const json&) override {}
    json post_event(const json&) override { return {}; }
    json post_counters(const json&) override { return {}; }
    json post_attendance(const json&) override { return {}; }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return {}; }
    std::string get_bytes(const std::string&) override { return ""; }
};

json nx_config(bool flag) {
    json cam = {{"id", 3}, {"code", "c3"}, {"name", "Cổng"}, {"rtsp_url", "rtsp://127.0.0.1:8554/restream/c3"},
                {"is_active", true}, {"codec", "h264"}, {"width", 1920}, {"height", 1080}};
    if (flag) cam["nx_best_shot"] = true;
    json det = json::parse(R"({"id": "coco_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco.cix"},
      "classes": ["person", "car"], "provides": ["detect:person", "detect:car"], "cost_ms": 3.0})");
    return {{"version", 1},
            {"cameras", {cam}},
            {"rules",
             {{{"id", 12}, {"camera_id", 3}, {"type", "intrusion"}, {"is_enabled", true},
               {"config", {{"polygon", square()}, {"confidence", 0.6}, {"min_duration_s", 0}, {"cooldown_s", 0}}},
               {"requires", {"detect:person"}}}}},
            {"models", {det}},
            {"employees", json::array()},
            {"plates", json::array()},
            {"settings", json::object()}};
}

}  // namespace

TEST_CASE("core: track shots only on nx_best_shot cameras, every displayed class, event tracks skipped") {
    std::string dir = tmpdir();
    NxApi api;
    api.cfg = nx_config(true);
    SnapEngine eng;
    NullMqttBus mq;
    Settings s;
    s.spool_dir = dir + "/spool";
    auto core = std::make_unique<Core>(s, &api, &eng, &mq, false);
    std::vector<Event> events;
    core->event_sink = [&](const Event& ev) { events.push_back(ev); };
    core->refresh_config();
    CHECK(core->best_shot_cams == std::set<std::string>{"3"});
    // a car (no rule uses cars, shown inside the drawn zone) and a person outside the zone: both shot
    core->on_message(boxes_msg(T0, {car(21, 0.2), person(22, 0.5, 0.5, 0.1, 0.2)}));
    // the person in the intrusion zone fires an event: its track is covered, the car keeps its snap
    for (int i = 1; i < 10 && events.empty(); ++i)
        core->on_message(boxes_msg(T0 + 100 * i, {car(21, 0.2), person(22, 0.5, 0.5, 0.1, 0.2)}));
    REQUIRE(!events.empty());
    CHECK(events[0].track == 22);
    bool car_shot = false;
    for (const auto& req : eng.snaps) car_shot = car_shot || req.rfind("shot-nx-3-car-21-", 0) == 0;
    CHECK(car_shot);
    // the person: never snapped (its event came first) or snapped and released by the event
    for (const auto& req : eng.snaps)
        if (req.rfind("shot-nx-3-person-22-", 0) == 0) CHECK(eng.was_discarded(req));
    json m = core->status()["track_shots"];
    CHECK(m["covered"] == 1);
    CHECK(m["held"] == 1);  // the car's
    // the camera is no longer an Nx camera: its snaps are released, no more shots
    api.cfg = nx_config(false);
    core->refresh_config();
    CHECK(core->best_shot_cams.empty());
    CHECK(core->track_shots->held() == 0);
    const size_t n = eng.snaps.size();
    core->on_message(boxes_msg(T0 + 5000, {car(30, 0.4)}));
    CHECK(eng.snaps.size() == n);
    core.reset();
    rm_rf(dir);
}
