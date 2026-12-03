// Port of runner/tests/test_runner_engine.py (Core with stubs + a real EngineManager driving
// runner/tools/fake_engine.py) and test_rules.py test_known_tracks_and_skip_crop_sync.
#include <sys/stat.h>

#include <cstdlib>
#include <fstream>
#include <thread>

#include "core.hpp"
#include "helpers.hpp"

using namespace t;

namespace {

const json PERSON_M = json::parse(R"({"id": "person_det", "type": "yolo_det", "stage": "frame", "files": {"2": "p_b2.cix", "8": "p_b8.cix"},
  "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"},
  "classes": ["person"], "provides": ["detect:person"], "cost_ms": 2.2})");
const json COCO_M = json::parse(R"({"id": "coco_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco.cix"},
  "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
  "provides": ["detect:person", "detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"], "cost_ms": 3.0})");
const json FIRE_M = json::parse(R"({"id": "fire_smoke", "type": "yolo_det", "stage": "lowfps", "fps": 2, "files": {"4": "fs.cix"},
  "classes": ["fire", "smoke"], "provides": ["detect:fire", "detect:smoke"]})");
const json FACE_DET_M = json::parse(R"({"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"], "files": {"1": "f.cix"},
  "provides": ["face:detect"], "cost_ms": 1.0})");
const json FACE_EMB_M = json::parse(R"({"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "files": {"1": "e.cix"},
  "output": {"dim": 512}, "provides": ["face:embed"], "cost_ms": 1.5})");

json base_config() {
    json square_poly = square();
    return {{"version", 3},
            {"cameras",
             {{{"id", 3}, {"code", "c3"}, {"name", "Cổng"}, {"rtsp_url", "rtsp://127.0.0.1:8554/restream/c3"},
               {"source_url", "rtsp://cam/3"}, {"is_active", true}, {"fps", 10}, {"codec", "h264"}, {"width", 1920},
               {"height", 1080}},
              {{"id", 4}, {"code", "c4"}, {"name", "Kho"}, {"rtsp_url", "rtsp://127.0.0.1:8554/restream/c4"}, {"is_active", true}},
              {{"id", 5}, {"code", "c5"}, {"name", "Off"}, {"rtsp_url", "rtsp://127.0.0.1:8554/restream/c5"},
               {"is_active", false}}}},
            {"rules",
             {{{"id", 12}, {"camera_id", 3}, {"type", "intrusion"}, {"is_enabled", true},
               {"config", {{"polygon", square_poly}, {"confidence", 0.6}, {"min_duration_s", 0}}}, {"event_type", "intrusion"},
               {"requires", {"detect:person"}}},
              {{"id", 13}, {"camera_id", 3}, {"type", "fire_smoke"}, {"is_enabled", true}, {"config", {{"confidence", 0.4}}}},
              {{"id", 14}, {"camera_id", 4}, {"type", "intrusion"}, {"is_enabled", false}, {"config", json::object()}},
              {{"id", 15}, {"camera_id", 5}, {"type", "intrusion"}, {"is_enabled", true}, {"config", json::object()}}}},
            {"models", {PERSON_M, COCO_M, FIRE_M, FACE_DET_M, FACE_EMB_M}},
            {"employees", {{{"id", 1}, {"name", "A"}, {"code", "NV1"}, {"embeddings", {{1.0, 0.0}}}}}},
            {"plates", json::array()},
            {"settings", json::object()}};
}

class StubApi : public IApi {
public:
    explicit StubApi(json cfg_) : cfg(std::move(cfg_)) {}
    json cfg;
    std::vector<json> events, statuses;
    json get_config() override { return cfg; }
    void post_status(const json& s) override { statuses.push_back(s); }
    json post_event(const json& p) override {
        events.push_back(p);
        return {};
    }
    json post_counters(const json&) override { return {}; }
    json post_attendance(const json&) override { return {}; }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return {}; }
    std::string get_bytes(const std::string&) override { return ""; }
};

class StubEngine : public IEngine {
public:
    std::map<std::string, json> models, cams;
    std::vector<std::string> snaps;
    std::vector<json> sent;
    void apply(const std::map<std::string, json>& m, const std::map<std::string, json>& c) override {
        models = m;
        cams = c;
    }
    std::set<std::string> camera_ids() override {
        std::set<std::string> o;
        for (const auto& [k, _] : cams) o.insert(k);
        return o;
    }
    bool send(const json& cmd) override {
        sent.push_back(cmd);
        return true;
    }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string& req) override { snaps.push_back(req); }
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

class StubMqtt : public IMqttBus {
public:
    std::vector<std::pair<std::string, json>> out;
    std::string metadata_topic(const std::string& cid) override { return "aibox/camera/" + cid + "/metadata"; }
    void publish(const std::string& t, const std::string& body, int) override { out.emplace_back(t, json::parse(body)); }
    bool connected() override { return true; }
    long long published() override { return 0; }
    long long dropped() override { return 0; }
};

struct Rig {
    std::string dir = tmpdir();
    StubApi api;
    StubEngine eng;
    StubMqtt mq;
    std::unique_ptr<Core> core;
    explicit Rig(json cfg) : api(std::move(cfg)) {
        Settings s;
        s.spool_dir = dir + "/spool";
        s.models_dir = "/var/lib/aibox/models";
        core = std::make_unique<Core>(s, &api, &eng, &mq, false);
    }
    ~Rig() {
        core.reset();
        rm_rf(dir);
    }
};

}  // namespace

TEST_CASE("apply_config_builds_engine_state") {
    Rig rig(base_config());
    CHECK(rig.core->refresh_config());
    CHECK(rig.eng.camera_ids() == std::set<std::string>{"3"});  // cam 4: no enabled rule, cam 5: inactive
    CHECK(rig.eng.cams["3"] == json::parse(R"({"cmd": "camera", "id": "3", "url": "rtsp://127.0.0.1:8554/restream/c3", "codec": "h264",
        "width": 1920, "height": 1080, "fps": 10.0, "model_fps": {"person_det": 10.0, "fire_smoke": 2.0},
        "models": ["person_det"], "crop_models": [],
        "lowfps_models": ["fire_smoke"], "classes": {"person_det": ["person"], "fire_smoke": ["fire", "smoke"]},
        "conf": 0.4})"));
    // every model of the config is loaded
    std::set<std::string> ms;
    for (const auto& [k, _] : rig.eng.models) ms.insert(k);
    CHECK(ms == std::set<std::string>{"person_det", "coco_det", "fire_smoke", "face_det", "face_emb"});
    CHECK(rig.eng.models["person_det"]["files"]["8"] == "/var/lib/aibox/models/p_b8.cix");
    CHECK(file_exists(rig.dir + "/spool/config.json"));
    // every rule type runs (C3): intrusion / fire_smoke are rule objects, reported like the face rules
    json st = rig.core->status();
    CHECK(st["rules"]["12"]["type"] == "intrusion");
    CHECK(!st["rules"]["12"].contains("not_implemented"));
    CHECK(st["rules"]["13"]["type"] == "fire_smoke");
    CHECK(st["counters"]["buckets"] == 0);
    // rule objects survive an identical refresh (dwell timers are not reset) and share the core's counter store
    auto obj = rig.core->rule_sets["3"]->rules[0];
    CHECK(obj->type == "intrusion");
    CHECK(obj->counters == rig.core->counters);
    rig.core->refresh_config();
    CHECK(rig.core->rule_sets["3"]->rules[0] == obj);
}

static json face_config() {
    json cfg = base_config();
    cfg["rules"].push_back({{"id", 16}, {"camera_id", 3}, {"type", "face_recognition"}, {"is_enabled", true},
                            {"config", {{"alert_on", "all"}, {"min_votes", 1}, {"similarity", 0.6}}}});
    return cfg;
}

TEST_CASE("face rule: camera command, rule objects survive an identical refresh") {
    Rig rig(face_config());
    rig.core->refresh_config();
    const json& cmd = rig.eng.cams["3"];
    CHECK(cmd["crop_models"] == json{"face_det", "face_emb"});
    CHECK(cmd["snap"] == json{1920, 1080});
    CHECK(cmd["fps"] == 10.0);  // camera fps 10 < face cap 20
    CHECK(cmd["model_fps"] == json{{"person_det", 10.0}, {"fire_smoke", 2.0}});
    // the face rule (id 16); the intrusion / fire rules of base_config come first (C3: they run too)
    auto face_rule = [&] {
        std::shared_ptr<Rule> out;
        for (auto& r : rig.core->rule_sets["3"]->rules)
            if (py_str(r->id) == "16") out = r;
        return out;
    };
    auto obj = face_rule();
    REQUIRE(obj);
    CHECK(obj->type == "face_recognition");
    rig.core->refresh_config();
    CHECK(face_rule() == obj);  // same object (votes / cooldowns kept)
    json cfg2 = face_config();
    cfg2["rules"][4]["config"]["similarity"] = 0.7;
    rig.api.cfg = cfg2;
    rig.core->refresh_config();
    CHECK(face_rule() != obj);  // changed config: new object
}

TEST_CASE("auto fps: face cameras capped at 20 when the source rate is unknown") {
    json cfg = face_config();
    cfg["cameras"][0].erase("fps");
    Rig rig(cfg);
    rig.core->refresh_config();
    CHECK(rig.eng.cams["3"]["fps"] == 20.0);  // the face type cap (this fixture's models have no fps_max)
    CHECK(rig.eng.cams["3"]["model_fps"] == json{{"person_det", 20.0}, {"fire_smoke", 2.0}});
}

TEST_CASE("per-pipeline fps: camera decodes at the fastest model, status shows planned and run rates") {
    json cfg = base_config();
    json head = json::parse(R"({"id": "head_det", "type": "yolo_det", "stage": "frame", "files": {"8": "h.cix"},
        "classes": ["head", "head"], "class_quality": ["bad", "good"], "provides": ["detect:head"], "fps_max": 20})");
    json coco6 = json::parse(R"({"id": "coco6_det", "type": "yolo_det", "stage": "frame", "files": {"8": "c.cix"},
        "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"], "provides": ["detect:person"], "fps_max": 15})");
    json fdet = FACE_DET_M;
    fdet["crop_of"] = {"person", "head"};
    cfg["models"] = {coco6, head, fdet, FACE_EMB_M};
    cfg["cameras"][0].erase("fps");
    cfg["rules"] = {{{"id", 12}, {"camera_id", 3}, {"type", "intrusion"}, {"is_enabled", true}, {"config", json::object()}},
                    {{"id", 16}, {"camera_id", 3}, {"type", "face_recognition"}, {"is_enabled", true}, {"config", json::object()}}};
    Rig rig(cfg);
    rig.core->refresh_config();
    const json& cmd = rig.eng.cams["3"];
    CHECK(cmd["fps"] == 20.0);
    CHECK(cmd["model_fps"] == json{{"coco6_det", 15.0}, {"head_det", 20.0}});
    CHECK(cmd["classes"]["coco6_det"] == json{"person"});
    rig.core->on_message(Stat{{{"per_cam", {{"3", {{"proc", 20}, {"dec", 20}, {"models", {{"head_det", 20.0}, {"coco6_det", 15.0}}}}}}}}});
    json st = rig.core->status();
    CHECK(st["cameras"]["3"]["model_fps"] == json{{"head_det", 20.0}, {"coco6_det", 15.0}});
    CHECK(st["cameras"]["3"]["model_fps_plan"] == json{{"coco6_det", 15.0}, {"head_det", 20.0}});
}

TEST_CASE("messages_flow_to_events_mqtt_status") {
    json fcfg = face_config();
    fcfg["rules"][0]["is_enabled"] = false;  // the intrusion rule would raise its own event first (see the C3 case)
    Rig rig(fcfg);
    Core& r = *rig.core;
    r.refresh_config();
    r.on_message(CamState{"3", true, 0, std::nullopt});
    r.on_message(Boxes{"3", T0, 1920, 1080, {person(1), person(2, 0.05)}});
    CHECK(rig.eng.snaps.empty());
    REQUIRE(!rig.mq.out.empty());
    CHECK(rig.mq.out.back().first == "aibox/camera/3/metadata");
    Attr a = face(1, {1.0, 0.0}, T0 + 10);
    r.on_message(a);
    REQUIRE(rig.eng.snaps.size() == 1);
    CHECK(starts_with(rig.eng.snaps[0], "ev-r16-cam3-t1-"));
    // skip_crop: track 1 known now
    bool skip = false;
    for (const auto& c : rig.eng.sent)
        if (c["cmd"] == "skip_crop" && c["cls"] == "person" && c["tracks"] == json{1}) skip = true;
    CHECK(skip);
    r.on_message(Stat{{{"decoded_fps", 10}, {"per_cam", {{"3", {{"proc", 9.5}, {"dec", 10}}}}}}});
    json st = r.status();
    CHECK(st["cameras"]["3"]["up"] == true);
    CHECK(st["cameras"]["3"]["fps"] == 9.5);
    CHECK(st["engine"]["decoded_fps"] == 10);
    CHECK(st["config_version"] == 3);
    CHECK(st["rules"]["16"]["type"] == "face_recognition");
    CHECK(st.contains("models_loaded"));
    auto item = r.events->pop_queued();
    REQUIRE(item);
    r.events->build(item->first, item->second);
    r.events->upload_pending();
    REQUIRE(rig.api.events.size() == 1);
    CHECK(rig.api.events[0]["camera_code"] == "c3");
    CHECK(rig.api.events[0]["ai_rule_id"] == 16);
    CHECK(rig.api.events[0]["details"]["extra"]["employee_id"] == 1);
}

TEST_CASE("known_tracks_and_skip_crop_sync") {
    Rig rig(json::object());
    std::shared_ptr<FaceRecognition> r =
        mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 2}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    run_frames(*r, {{person(1), person(2)}});
    for (int i = 0; i < 2; ++i) {
        cr.on_attr(face(1, unit(1), T0 + i));       // known
        cr.on_attr(face(2, unit(80 + i), T0 + i));  // stranger: keeps being checked
    }
    CHECK(cr.known_tracks() == std::vector<int>{1});
    double t = 1000;
    rig.core->clock = [&] { return t; };
    rig.core->sync_skip_crop("3", cr);
    rig.core->sync_skip_crop("3", cr);  // unchanged and recent: not resent
    CHECK(json(rig.eng.sent) == json::parse(R"([{"cmd": "skip_crop", "id": "3", "cls": "person", "tracks": [1]},
                                               {"cmd": "skip_crop", "id": "3", "cls": "head", "tracks": []}])"));
    t += 6;
    rig.core->sync_skip_crop("3", cr);  // > 5 s later: resent (an engine camera restart forgets the list)
    CHECK(rig.eng.sent.size() == 4);
}

TEST_CASE("crop_only: nothing sent without plate rules") {
    Rig rig(face_config());
    rig.core->refresh_config();
    rig.eng.sent.clear();
    rig.core->sync_crop_only("3", rig.core->rule_sets["3"].get(), {person(1)});
    rig.core->sync_crop_only("3", nullptr, {});
    CHECK(rig.eng.sent.empty());
}

TEST_CASE("engine_env") {
    std::map<std::string, std::string> base = {{"LD_LIBRARY_PATH", "/x"}};
    auto env = engine_env(&base);
    CHECK(env["LD_LIBRARY_PATH"] == "/usr/share/cix/lib/onnxruntime:/usr/share/cix/lib:/x");
    CHECK(env["MALLOC_MMAP_THRESHOLD_"] == "131072");
    CHECK(env["MALLOC_ARENA_MAX"] == "2");
}

TEST_CASE("engine_manager_with_fake_engine") {
    std::string fake = std::string(AIBOX_REPO_DIR) + "/runner/tools/fake_engine.py";
    if (!file_exists(fake) || system("python3 -c 'import PIL' >/dev/null 2>&1") != 0) {
        MESSAGE("python3 + Pillow or fake_engine.py missing: skipped");
        return;
    }
    std::string dir = tmpdir();
    setenv("AIBOX_SNAP_DIR", dir.c_str(), 1);
    Signal stop;
    std::mutex mu;
    std::vector<Message> got;
    EngineManager eng({"python3", fake}, [&](const Message& m) {
        std::lock_guard<std::mutex> lk(mu);
        got.push_back(m);
    }, stop);
    eng.apply({{"person_det", {{"cmd", "model"}, {"id", "person_det"}, {"type", "yolo_det"}, {"stage", "frame"}, {"files", json::object()}}}},
              {{"3", {{"cmd", "camera"}, {"id", "3"}, {"url", "rtsp://x"}, {"fps", 20}, {"models", {"person_det"}},
                      {"crop_models", json::array()}, {"lowfps_models", json::array()}, {"classes", {{"person_det", {"person"}}}},
                      {"conf", 0.5}}}});
    eng.start();
    auto count_boxes = [&] {
        std::lock_guard<std::mutex> lk(mu);
        size_t n = 0;
        for (const auto& m : got) n += std::holds_alternative<Boxes>(m);
        return n;
    };
    double deadline = mono_s() + 20;
    while (mono_s() < deadline && count_boxes() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(count_boxes() > 0);
    {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& m : got)
            if (const auto* b = std::get_if<Boxes>(&m)) {
                CHECK(b->cam == "3");
                break;
            }
    }
    CHECK(eng.loaded() == std::vector<std::string>{"person_det"});
    // the fake engine imports Pillow lazily, on its first snapshot: on a box whose disk is saturated (pi6: USB disk
    // ~95 % busy) that cold import took > 5 s once in 20 ASan runs. Not an EngineManager delay (the reply is handled
    // as soon as it is read): the first snap gets a cold-start allowance.
    auto snap = eng.snap("3", "ev-test", 30);
    REQUIRE(snap);
    CHECK(snap->ok);
    std::string data;
    REQUIRE(read_file(*snap->path, data));
    CHECK(data.substr(0, 2) == "\xff\xd8");
    // diff: removing the camera sends del, the fake engine stops emitting it
    eng.apply({}, {});
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    size_t n = count_boxes();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    CHECK(count_boxes() == n);
    // a crashed engine is restarted and the desired state replayed
    stop.set();
    eng.stop();
    CHECK(!eng.running());
    unsetenv("AIBOX_SNAP_DIR");
    rm_rf(dir);
}

TEST_CASE("engine_manager restarts a dying engine and replays the desired state") {
    std::string dir = tmpdir();
    // an "engine" that prints its first command back as a log line, then exits
    std::string script = dir + "/eng.sh";
    write_file(script, "#!/bin/sh\nread line\necho \"{\\\"t\\\":\\\"camstate\\\",\\\"cam\\\":\\\"3\\\",\\\"up\\\":true}\"\nexit 3\n");
    chmod(script.c_str(), 0755);
    Signal stop;
    std::atomic<int> ups{0};
    EngineManager eng({script}, [&](const Message& m) {
        if (std::holds_alternative<CamState>(m)) ups++;
    }, stop);
    eng.apply({}, {{"3", {{"cmd", "camera"}, {"id", "3"}}}});
    eng.start();
    double deadline = mono_s() + 30;  // first restart after the 2 s backoff (slow, loaded CI box)
    while (mono_s() < deadline && ups < 2) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(ups >= 2);  // first run + restart after the 2 s backoff
    CHECK(eng.restarts() >= 1);
    stop.set();
    eng.stop();
    rm_rf(dir);
}

TEST_CASE("engine_manager: an engine that stops reading stdin cannot block the core") {
    std::string dir = tmpdir();
    std::string script = dir + "/deaf.sh";  // keeps stdin open, never reads it
    write_file(script, "#!/bin/sh\nexec sleep 60\n");
    chmod(script.c_str(), 0755);
    Signal stop;
    EngineManager eng({script}, [](const Message&) {}, stop);
    eng.write_timeout_s = 0.5;
    eng.start();
    double deadline = mono_s() + 10;
    while (mono_s() < deadline && !eng.running()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(eng.running());
    json big = {{"cmd", "camera"}, {"id", "3"}, {"pad", std::string(16384, 'x')}};
    double t0 = mono_s();
    for (int i = 0; i < 64; ++i) eng.send(big);  // the 64 KiB pipe fills after ~4 lines
    double took = mono_s() - t0;
    // sends only queue (the writer thread writes): the caller - the stdout reader running the rules, above all -
    // never waits on the full pipe (2026-11-24: it did, for up to 9 s, while the engine waited on its stdout)
    CHECK(took < 0.3);
    deadline = mono_s() + 5;
    while (mono_s() < deadline && eng.stdin_stalls() < 1) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(eng.stdin_stalls() == 1);  // the writer gives up after write_timeout_s and kills the instance
    deadline = mono_s() + 15;
    while (mono_s() < deadline && eng.restarts() < 1) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(eng.restarts() >= 1);  // the killed instance is restarted
    stop.set();
    eng.stop();
    rm_rf(dir);
}

TEST_CASE("engine_manager: queued stdin commands arrive in order") {
    std::string dir = tmpdir();
    std::string script = dir + "/cat.sh";  // writes everything it reads to a file
    write_file(script, "#!/bin/sh\nexec cat > \"$0.in\"\n");
    chmod(script.c_str(), 0755);
    Signal stop;
    EngineManager eng({script}, [](const Message&) {}, stop);
    eng.start();
    double deadline = mono_s() + 10;
    while (mono_s() < deadline && !eng.running()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(eng.running());
    for (int i = 0; i < 200; ++i) CHECK(eng.send({{"cmd", "snap"}, {"id", "3"}, {"req", "r" + std::to_string(i)}}));
    std::string got;
    deadline = mono_s() + 10;
    while (mono_s() < deadline) {
        got.clear();
        read_file(script + ".in", got);
        if (std::count(got.begin(), got.end(), '\n') >= 200) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    size_t pos = 0;
    bool in_order = true;
    for (int i = 0; i < 200 && in_order; ++i) {
        size_t p = got.find("\"r" + std::to_string(i) + "\"", pos);
        in_order = p != std::string::npos;
        pos = p;
    }
    CHECK(in_order);
    stop.set();
    eng.stop();
    rm_rf(dir);
}

TEST_CASE("sweep_shots deletes stale best-moment snaps only") {
    std::string dir = tmpdir();
    write_file(dir + "/shot-3-1-car-4-1.jpg", "x");
    write_file(dir + "/ev-1.jpg", "x");
    CHECK(sweep_shots(dir, -1) == 1);
    CHECK(file_exists(dir + "/ev-1.jpg"));
    CHECK(parse_rate(json("30000/1001")) == 29.97);
    CHECK(parse_rate(json("0/0")) == 0.0);
    rm_rf(dir);
}

TEST_CASE("shadow mode: --no-post builds events but posts nothing; --cameras limits the cameras") {
    std::map<std::string, std::string> none;
    Settings parsed = Settings::load({"--env-file", "/nonexistent", "--dry-run", "--cameras", "3, 9"}, &none);
    CHECK(parsed.no_post);
    CHECK(parsed.only_cameras == std::set<std::string>{"3", "9"});
    CHECK(!Settings::load({"--env-file", "/nonexistent"}, &none).no_post);

    std::string dir = tmpdir();
    StubApi api(face_config());
    StubMqtt mq;
    Settings s;
    s.spool_dir = dir + "/spool";
    s.no_post = true;
    {
        StubEngine eng;
        Core core(s, &api, &eng, &mq, false);
        core.refresh_config();
        CHECK(eng.camera_ids() == std::set<std::string>{"3"});
        core.on_message(Boxes{"3", T0, 1920, 1080, {person(1)}});
        core.on_message(face(1, {1.0, 0.0}, T0 + 10));
        auto item = core.events->pop_queued();
        REQUIRE(item);
        core.events->build(item->first, item->second);
        CHECK(core.events->upload_pending() == false);  // nothing is sent
        CHECK(api.events.empty());
        CHECK(core.events->metrics()["pending"] == 1);  // kept in the own spool
        CHECK(core.status()["no_post"] == true);
    }
    Settings s2 = s;
    s2.only_cameras = {"4"};
    StubEngine eng2;
    Core core2(s2, &api, &eng2, &mq, false);
    core2.refresh_config();
    CHECK(eng2.camera_ids().empty());  // camera 3 filtered out, camera 4 has no enabled rule
    rm_rf(dir);
}

TEST_CASE("face zone: crop_only for heads / persons inside the zone, LiveView hides the rest") {
    json cfg = face_config();
    cfg["rules"][4]["config"]["polygon"] = square();
    cfg["rules"][0]["is_enabled"] = false;  // a person function on the camera shows every person box (see below)
    Rig rig(cfg);
    Core& r = *rig.core;
    r.refresh_config();
    r.on_message(CamState{"3", true, 0, std::nullopt});
    r.on_message(Boxes{"3", T0, 1920, 1080, {person(1), person(2, 0.05)}});  // 1 inside, 2 left of the zone
    json only;
    for (const auto& c : rig.eng.sent)
        if (c["cmd"] == "crop_only" && c["cls"] == "person") only = c;
    CHECK(only["tracks"] == json{1});
    REQUIRE(!rig.mq.out.empty());
    std::vector<int> shown;
    for (const auto& b : rig.mq.out.back().second["bounding_boxes"]) shown.push_back(b["track_id"].get<int>());
    CHECK(shown == std::vector<int>{1});
    // track 2 walks into the zone: cropped from then on
    rig.eng.sent.clear();
    r.on_message(Boxes{"3", T0 + 100, 1920, 1080, {person(1), person(2, 0.5)}});
    for (const auto& c : rig.eng.sent)
        if (c["cmd"] == "crop_only" && c["cls"] == "person") only = c;
    CHECK(only["tracks"] == json{1, 2});
}

TEST_CASE("camera status: a dropped camera is not down, a short reconnect stays up") {
    Rig rig(face_config());
    Core& r = *rig.core;
    double now = 100.0;
    r.clock = [&now] { return now; };
    r.refresh_config();
    r.on_message(CamState{"3", true, 0, std::nullopt});
    r.on_message(CamState{"3", false, 1, std::string("eof")});  // looping stream restarts
    CHECK(r.status()["cameras"]["3"]["up"] == true);
    now += 25;
    CHECK(r.status()["cameras"]["3"]["up"] == false);  // really down
    r.on_message(CamState{"3", true, 1, std::nullopt});
    CHECK(r.status()["cameras"]["3"]["up"] == true);
    r.on_message(CamState{"9", false, 0, std::nullopt});  // a camera the config does not run
    CHECK(!r.status()["cameras"].contains("9"));
    json cfg = face_config();
    cfg["rules"] = json::array();  // AI turned off on camera 3: the engine stops it and reports it down
    rig.api.cfg = cfg;
    r.refresh_config();
    r.on_message(CamState{"3", false, 1, std::nullopt});
    CHECK(!r.status()["cameras"].contains("3"));
}

// C3 (C2's port of test_runner_engine.py test_messages_flow_to_events_mqtt_status with the real intrusion rule 12)
TEST_CASE("intrusion: engine boxes -> event, LiveView alert + zone, status, posted event (C3)") {
    Rig rig(base_config());
    Core& r = *rig.core;
    r.refresh_config();
    r.on_message(CamState{"3", true, 0, std::nullopt});
    r.on_message(Boxes{"3", T0, 1920, 1080, {person(1), person(2, 0.05)}});
    REQUIRE(rig.eng.snaps.size() == 1);
    CHECK(starts_with(rig.eng.snaps[0], "ev-r12-cam3-t1-"));
    REQUIRE(!rig.mq.out.empty());
    const auto& [topic, payload] = rig.mq.out.back();
    CHECK(topic == "aibox/camera/3/metadata");
    CHECK(py_truthy(payload["alert"]));
    CHECK(payload["polygons"].size() == 1);
    for (const auto& b : payload["bounding_boxes"])  // no face rule: the Vietnamese class name, the violator red
        CHECK(b["label"] == "Người");
    CHECK(payload["bounding_boxes"][0]["color"] == "#ef4444");
    json st = r.status();
    CHECK(st["rules"]["12"]["type"] == "intrusion");
    CHECK(st["rules"]["12"]["active"] == true);
    auto item = r.events->pop_queued();
    REQUIRE(item);
    CHECK(item->first.rule_type == "intrusion");
    r.events->build(item->first, item->second);
    r.events->upload_pending();
    REQUIRE(rig.api.events.size() == 1);
    CHECK(rig.api.events[0]["camera_code"] == "c3");
    CHECK(rig.api.events[0]["ai_rule_id"] == 12);
    CHECK(rig.api.events[0]["event_type"] == "intrusion");
}

// settings.events.save_image = false (/runtime/config): the face event is still sent, without a snap request or an
// image; a rule with config.save_image = "always" keeps its images
TEST_CASE("events_save_image_off_from_runtime_config") {
    json fcfg = face_config();
    fcfg["rules"][0]["is_enabled"] = false;
    fcfg["settings"]["events"] = {{"image", "overview"}, {"crop_max_side", 480}, {"save_image", false}, {"jpeg_quality", 70}};
    {
        Rig rig(fcfg);
        Core& r = *rig.core;
        r.refresh_config();
        CHECK(!r.events->save_images());
        r.on_message(CamState{"3", true, 0, std::nullopt});
        r.on_message(Boxes{"3", T0, 1920, 1080, {person(1), person(2, 0.05)}});
        r.on_message(face(1, {1.0, 0.0}, T0 + 10));
        CHECK(rig.eng.snaps.empty());  // no snap requested
        auto item = r.events->pop_queued();
        REQUIRE(item);
        r.events->build(item->first, item->second);
        r.events->upload_pending();
        REQUIRE(rig.api.events.size() == 1);
        CHECK(!rig.api.events[0].contains("image_base64"));
        CHECK(!rig.api.events[0].contains("media"));
        CHECK(rig.api.events[0]["details"]["image"]["src"] == "off");
        CHECK(rig.api.events[0]["details"]["extra"]["employee_id"] == 1);
    }
    for (auto& rl : fcfg["rules"])
        if (rl["id"] == 16) rl["config"]["save_image"] = "always";
    Rig rig(fcfg);
    Core& r = *rig.core;
    r.refresh_config();
    r.on_message(CamState{"3", true, 0, std::nullopt});
    r.on_message(Boxes{"3", T0, 1920, 1080, {person(1), person(2, 0.05)}});
    r.on_message(face(1, {1.0, 0.0}, T0 + 10));
    CHECK(rig.eng.snaps.size() == 1);
}

TEST_CASE("probed source fps too low (Nx relay start): the decoded rate replaces it, camera re-planned") {
    std::string dir = tmpdir();
    json cfg = base_config();
    for (const char* k : {"codec", "width", "height", "fps"}) cfg["cameras"][0].erase(k);
    const std::string url = "rtsp://127.0.0.1:8554/restream/c3";
    make_dirs(dir + "/spool");
    {
        // ffprobe read 5 fps from the first timestamps of a 15 fps stream (cached)
        std::ofstream f(dir + "/spool/probe.json");
        f << json{{url, {1920, 1080, "h264", 5.0, wall_s()}}}.dump();
    }
    StubApi api(cfg);
    StubMqtt mq;
    StubEngine eng;
    Settings s;
    s.spool_dir = dir + "/spool";
    Core core(s, &api, &eng, &mq, false);
    core.refresh_config();
    CHECK(eng.cams["3"]["src_fps"] == 5.0);
    CHECK(eng.cams["3"]["fps"] == 5.0);
    json st = {{"per_cam", {{"3", {{"proc", 5}, {"dec", 15.02}}}}}};
    core.on_message(Stat{st});
    core.on_message(Stat{st});
    CHECK(core.status()["cameras"]["3"]["src_fps"] == 5.0);  // not after 2 stats
    core.on_message(Stat{{{"per_cam", {{"3", {{"proc", 5}, {"dec", 6}}}}}}});  // close to the probe: resets
    core.on_message(Stat{st});
    core.on_message(Stat{st});
    CHECK(core.status()["cameras"]["3"]["src_fps"] == 5.0);
    core.on_message(Stat{st});  // 3 in a row
    CHECK(core.status()["cameras"]["3"]["src_fps"] == 15.0);
    core.refresh_config();  // what the config loop does on the re-plan request
    CHECK(eng.cams["3"]["src_fps"] == 15.0);
    CHECK(eng.cams["3"]["fps"] > 5.0);
    std::ifstream pf(dir + "/spool/probe.json");
    CHECK(json::parse(pf)[url][3] == 15.0);  // kept across restarts (until PROBE_TTL_S)
    rm_rf(dir);
}
