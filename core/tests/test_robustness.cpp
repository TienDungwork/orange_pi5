// Robustness / memory-safety cases beyond the Python port: hostile engine lines, configs, images; per-track state
// eviction; resources released on every path.
#include <sys/wait.h>

#include <cmath>

#include "annotate.hpp"
#include "core.hpp"
#include "events.hpp"
#include "helpers.hpp"
#include "image.hpp"
#include "process.hpp"

using namespace t;

TEST_CASE("parse_line rejects hostile input without crashing") {
    std::vector<std::string> bad = {
        std::string(200, '[') + std::string(200, ']'),                       // deep nesting
        "{\"t\":\"boxes\",\"objs\":" + std::string(100, '[') + "1" + std::string(100, ']') + "}",
        R"({"t":"boxes","cam":"3","ts":1e999,"objs":[]})",                    // inf timestamp
        R"({"t":"boxes","cam":"3","ts":-5,"objs":[]})",                       // negative timestamp
        R"({"t":"boxes","cam":"3","ts":9.3e18,"objs":[]})",                   // out of long long range
        R"({"t":"boxes","cam":"3","ts":1,"objs":[{"track":null}]})",          // null track
        R"({"t":"boxes","cam":"3","ts":1,"objs":[{"track":"x"}]})",
        R"({"t":"boxes","cam":"3","ts":1,"objs":[{"rw":0.1}]})",              // raw box without rx
        R"({"t":"attr","cam":"3","track":1e300})",
        R"({"t":"boxes","cam":"3","ts":NaN})",
    };
    for (const auto& l : bad) {
        try {
            auto m = parse_line(l);
            if (m) {
                if (auto* b = std::get_if<Boxes>(&*m)) CHECK(b->ts >= 0);
            }
        } catch (const std::exception&) {
            // rejected: the engine reader logs "bad engine line"
        }
    }
    CHECK(!parse_line(std::string(MAX_LINE_BYTES + 1, ' ')));
    // values that parse: wrong types become defaults, infinities stay finite where they reach pixels
    // (1e999 or "w":"x" reject the whole line, in the Python runner too: json.loads / int() raise)
    CHECK(!parse_line(R"({"t":"boxes","cam":"3","ts":1,"objs":[{"x":1e999}]})"));
    auto m = parse_line(R"({"t":"boxes","cam":3,"ts":"1760000000000","w":"1920","objs":[{"x":7.5,"y":"0.5","w":-1,"h":null,"cls":5,"conf":[],"track":2.9}, 7]})");
    REQUIRE(m);
    const Boxes& b = std::get<Boxes>(*m);
    CHECK(b.cam == "3");
    CHECK(b.ts == 1760000000000LL);
    REQUIRE(b.objs.size() == 1);
    CHECK(b.objs[0].track == 2);
    CHECK(b.objs[0].cls == "5");
    BBox bb = b.objs[0].bbox();
    CHECK(bb.x == 1.0);
    CHECK(bb.w == 0.0);
}

TEST_CASE("python coercion edges are defined behaviour") {
    CHECK(!py_int(json(1e300)));
    CHECK(!py_int(json(-1e300)));
    CHECK(!py_int(json(std::numeric_limits<unsigned long long>::max())));
    CHECK(!py_int(json("99999999999999999999999")));
    CHECK(py_round_int(1e300) == std::numeric_limits<long long>::max());
    CHECK(py_round_int(std::nan("")) == 0);
    CHECK(attendance_num(json("99999999999999999999999")) == "99999999999999999999999");
    CHECK(b64decode("!!!@@@") == "");
}

TEST_CASE("images: huge or corrupt input is refused") {
    Image huge(MAX_IMAGE_SIDE + 1, 10);
    CHECK(huge.empty());
    Image neg(-5, 10);
    CHECK(neg.empty());
    CHECK(jpeg_encode(neg, 80).empty());
    std::string jpeg = jpeg_encode(Image(64, 48, {1, 2, 3}), 80);
    for (size_t cut : {size_t(0), size_t(3), jpeg.size() / 2}) {
        std::string t = jpeg.substr(0, cut);
        Image out;
        (void)jpeg_decode(t, out);
        Event ev;
        ev.bbox = BBox{0.1, 0.1, 0.5, 0.5};
        ev.title = "x";
        (void)annotate(t, ev);
        (void)head_crop(t, *ev.bbox);
    }
    Event ev;
    ev.title = "x";
    ev.bbox = BBox{0.0, 0.0, 1.0, 1.0};
    ev.image_max_w = 0;  // nonsense size: no resize, no crash
    CHECK(annotate(jpeg, ev));
    CHECK(!object_crop(jpeg, BBox{0.5, 0.5, 0.0, 0.0}, std::string("x")));
    CHECK(object_crop(jpeg, BBox{0.0, 0.0, 1.0, 1.0}, std::string(500, 'W'), 88, 1));
}

TEST_CASE("per-track state is freed when tracks go away (all face rules)") {
    auto ctx = ctx_v05();
    std::vector<std::shared_ptr<FaceVoting>> rules = {
        mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "all"}}, 1, ctx),
        mk<FaceAttendance>({{"similarity", 0.6}}, 2, ctx),
        mk<UnauthorizedPerson>({{"similarity", 0.6}, {"polygon", full()}, {"unknown_timeout_s", 1}}, 3, ctx)};
    for (auto& r : rules) {
        for (int k = 0; k < 50; ++k) {  // 50 tracks: each votes a few times, then disappears
            long long t0 = T0 + k * 1000;
            run_frames(*r, {{person(k)}}, 10, t0);
            for (int i = 0; i < 4; ++i) r->attr(face(k, unit(k % 2 ? 1 : 60 + (k % 30)), t0 + 100 * i), t0 + 100 * i);
        }
        run_frames(*r, rep({}, 5), 1, T0 + 50 * 1000 + 20000);  // 20 s later: everything past track_gc_s
        CHECK(r->votes.empty());
        CHECK(r->qual.empty());
        CHECK(r->best.empty());
        CHECK(r->decided.empty());
        CHECK(r->vote_t.empty());
        CHECK(r->fired_as.empty());
        CHECK(r->seen.empty());
        CHECK(r->boxes.empty());
        CHECK(r->labels.empty());
        CHECK(r->violating.empty());
    }
    auto* fa = dynamic_cast<FaceAttendance*>(rules[1].get());
    CHECK(fa->recorded.empty());
    auto* up = dynamic_cast<UnauthorizedPerson*>(rules[2].get());
    CHECK(up->enter.empty());
}

namespace {
class CountingEngine : public IEngine {
public:
    std::vector<std::string> snaps, discarded;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string& req) override { snaps.push_back(req); }
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string& req) override { discarded.push_back(req); }
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};
}  // namespace

TEST_CASE("a dropped event releases its snapshot") {
    std::string dir = tmpdir();
    Signal stop;
    CountingEngine eng;
    EventPipeline pipe(dir, &eng, [](const std::string&) { return json(); }, nullptr, stop);
    Event ev;
    ev.rule_id = 1;
    ev.camera_id = "3";
    for (int i = 0; i < 300; ++i) {
        ev.ts = T0 + i;
        pipe.submit(ev);
    }
    CHECK(pipe.skipped == 300 - 256);
    CHECK(eng.discarded.size() == 300 - 256);
    rm_rf(dir);
}

TEST_CASE("config with wrong types and missing fields is applied or rejected cleanly") {
    std::string dir = tmpdir();
    struct Api : IApi {
        json get_config() override { return json::object(); }
        void post_status(const json&) override {}
        json post_event(const json&) override { return {}; }
        json post_counters(const json&) override { return {}; }
        json post_attendance(const json&) override { return {}; }
        std::vector<json> pending_faces() override { return {}; }
        json post_face_embeddings(const json&) override { return {}; }
        std::string get_bytes(const std::string&) override { return ""; }
    } api;
    CountingEngine eng;
    Settings s;
    s.spool_dir = dir;
    Core core(s, &api, &eng, nullptr, false);
    std::vector<json> cfgs = {
        json(), json::array(), json(5),
        {{"cameras", "x"}, {"rules", 5}, {"models", {1, nullptr, "m"}}, {"employees", {{{"embeddings", "x"}}}}},
        {{"cameras", {{{"id", 3}, {"rtsp_url", 5}, {"is_active", "yes"}, {"width", "x"}, {"codec", 1}, {"height", 2}}}},
         {"rules", {{{"id", nullptr}, {"camera_id", 3}, {"type", "face_recognition"}, {"config", {{"similarity", "x"}, {"min_votes", 1e300},
                                                                                              {"schedule", {{{"days", "x"}}}}, {"polygon", 5}}}}}},
         {"models", {{{"id", "m"}, {"provides", "x"}, {"classes", 3}, {"files", {{"1", 5}}}, {"cost_ms", "fast"}}}},
         {"employees", {{{"id", 1}, {"embeddings", {{1, "a", 2}, {1.0, 2.0}, {}}}}}},
         {"settings", {{"events", {{"crop_max_side", 1e300}, {"image", 5}}}}}},
    };
    for (const auto& c : cfgs) {
        try {
            core.apply_config(c);
        } catch (const std::exception&) {
        }
        (void)core.status();
    }
    // a frame and a face vote on whatever was built
    core.on_message(Boxes{"3", T0, 1920, 1080, {person(1)}});
    core.on_message(face(1, {1.0, 2.0}, T0));
    rm_rf(dir);
}

TEST_CASE("spawn_process: exec errors are reported, fds are closed") {
    int err = 0;
    SpawnSpec spec;
    spec.argv = {"/nonexistent/binary"};
    pid_t pid = spawn_process(spec, err);
    if (pid < 0) {
        CHECK(err == ENOENT);  // glibc posix_spawn reports exec errors
    } else {  // under valgrind CLONE_VFORK becomes a plain fork: the child exits 127 instead
        int st = 0;
        REQUIRE(waitpid(pid, &st, 0) == pid);
        CHECK(WIFEXITED(st));
        CHECK(WEXITSTATUS(st) == 127);
    }
    CHECK(run_capture({"sh", "-c", "echo hi"}, 5) == std::optional<std::string>("hi\n"));
    CHECK(!run_capture({"sh", "-c", "exit 3"}, 5));
    CHECK(!run_capture({"sh", "-c", "sleep 5"}, 0.2));  // killed on timeout
    CHECK(find_exe("sh", "/bin:/usr/bin") != "");
    UniqueFd a, b;
    REQUIRE(make_pipe(a, b));
    int fa = a.get();
    UniqueFd moved = std::move(a);
    CHECK(moved.get() == fa);
    CHECK(!a.valid());
}
