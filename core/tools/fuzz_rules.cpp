// aibox-core-fuzz: randomised robustness test of the rule configs, polygon / line parsing and the engine protocol,
// run under ASan + UBSan. Every iteration builds a random runtime config (every rule type, configs full of wrong types,
// NaN / inf / huge numbers, empty / single-point / degenerate / pixel polygons, schedules), applies it to a real Core
// (stub API / engine / MQTT) and feeds random engine lines (valid JSON, then byte-mutated) through parse_line and
// Core::on_message. Exceptions are expected (bad input); crashes, sanitizer reports and leaks are the failures.
//   aibox-core-fuzz [--seconds 600] [--seed 1] [--spool DIR]
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <set>

#include "core.hpp"

using namespace aibox;

namespace {

class StubApi : public IApi {
public:
    json cfg;
    json get_config() override { return cfg; }
    void post_status(const json&) override {}
    json post_event(const json&) override { return json::object(); }
    json post_counters(const json&) override { return json::object(); }
    json post_attendance(const json&) override { return json::object(); }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return json::object(); }
    std::string get_bytes(const std::string&) override { return ""; }
};

class StubEngine : public IEngine {
public:
    std::map<std::string, json> cams;
    long long sent = 0;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>& c) override { cams = c; }
    std::set<std::string> camera_ids() override {
        std::set<std::string> out;
        for (const auto& [k, _] : cams) out.insert(k);
        return out;
    }
    bool send(const json&) override {
        ++sent;
        return true;
    }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string&, const std::string&) override { ++sent; }
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string&) override { ++sent; }
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

class StubMqtt : public IMqttBus {
public:
    long long n = 0;
    std::string metadata_topic(const std::string& cid) override { return "x/" + cid; }
    void publish(const std::string&, const std::string& body, int) override { n += static_cast<long long>(!body.empty()); }
    bool connected() override { return true; }
    long long published() override { return n; }
    long long dropped() override { return 0; }
};

struct Gen {
    std::mt19937_64 rng;
    explicit Gen(unsigned long long seed) : rng(seed) {}
    int i(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
    double u(double lo = 0, double hi = 1) { return std::uniform_real_distribution<double>(lo, hi)(rng); }
    bool p(double prob) { return u() < prob; }
    template <class T>
    const T& pick(const std::vector<T>& v) { return v[static_cast<size_t>(i(0, static_cast<int>(v.size()) - 1))]; }

    json number() {
        switch (i(0, 11)) {
            case 0: return 0;
            case 1: return -1;
            case 2: return 1e300;
            case 3: return -1e300;
            case 4: return "nan";
            case 5: return "inf";
            case 6: return "-inf";
            case 7: return "12";
            case 8: return i(-5, 100000);
            case 9: return 9223372036854775807LL;
            case 10: return u(-2, 3);
            default: return u(0, 1);
        }
    }
    json junk(int depth = 0) {
        switch (i(0, 8)) {
            case 0: return nullptr;
            case 1: return p(0.5);
            case 2: return "";
            case 3: return std::string("x\xc3\xa9\xe1\xba\xbf") + std::to_string(i(0, 9));
            case 4: return depth < 2 ? json::array({junk(depth + 1), junk(depth + 1)}) : json::array();
            case 5: return depth < 2 ? json{{"x", junk(depth + 1)}} : json::object();
            default: return number();
        }
    }
    json coord() { return p(0.85) ? json(u(-0.2, 1.2)) : (p(0.5) ? number() : junk()); }
    json points(int max_n) {
        int n = i(0, max_n);
        json pts = json::array();
        bool obj = p(0.5);
        for (int k = 0; k < n; ++k) {
            if (p(0.05)) {
                pts.push_back(junk());
                continue;
            }
            json x = coord(), y = coord();
            if (p(0.1) && k > 0) {  // degenerate: repeat the previous point
                pts.push_back(pts.back());
                continue;
            }
            pts.push_back(obj ? json{{"x", x}, {"y", y}} : json::array({x, y}));
        }
        if (p(0.2)) {  // pixel coordinates with the frame size
            json px = json::array();
            for (int k = 0; k < n; ++k) px.push_back({{"x", u(0, 1920)}, {"y", u(0, 1080)}});
            json key = pick(std::vector<json>{"points", "polygon", "line", "pointPolygon"});
            return {{key.get<std::string>(), px}, {"width", p(0.8) ? json(1920) : junk()}, {"height", p(0.8) ? json(1080) : junk()}};
        }
        if (p(0.05)) return junk();
        return pts;
    }
    json schedule() {
        json s = json::array();
        for (int k = i(0, 2); k > 0; --k) {
            json w = json::object();
            if (p(0.7)) w["days"] = p(0.8) ? json::array({i(-3, 9), i(0, 6)}) : junk();
            if (p(0.8)) w["start"] = p(0.8) ? json(std::to_string(i(0, 25)) + ":" + std::to_string(i(0, 70))) : junk();
            if (p(0.8)) w["end"] = p(0.8) ? json(std::to_string(i(0, 25)) + ":" + std::to_string(i(0, 70))) : junk();
            s.push_back(p(0.9) ? w : junk());
        }
        return s;
    }
};

const std::vector<std::string> CLASSES = {"person", "head", "car", "motorbike", "bus", "truck", "fire", "smoke", "bicycle", "dog"};
const std::vector<std::string> KEYS = {
    "confidence", "cooldown_s", "track_cooldown_s", "min_duration_s", "dwell_s", "max_move", "max_count", "sustain_s",
    "hysteresis", "trigger_margin", "settle_frames", "rebounce_s", "direction", "wrong_way", "min_people", "absent_s",
    "present_s", "report_return", "min_frames", "window_s", "alert_on", "early_conf", "early_area", "certain_conf",
    "min_text_conf", "in_direction", "max_stay_h", "distance_m", "speed_limit_kmh", "min_traverse", "read_plate",
    "capacity", "min_stay_s", "alert_free", "max_people", "max_wait_s", "lying_ratio", "min_down_s", "require_fall",
    "fall_window_s", "decide_wait_s", "similarity", "min_votes", "anchor", "fps", "notify", "severity", "name",
    "mode", "allowed_departments", "allowed_employees", "unknown_timeout_s", "checkin_event", "sighting_cooldown_min"};

json random_config(Gen& g, int version) {
    json cams = json::array(), rules = json::array();
    int n_cams = g.i(1, 3);
    int rid = 1;
    for (int c = 0; c < n_cams; ++c) {
        int cid = 10 + c;
        cams.push_back({{"id", g.p(0.95) ? json(cid) : g.junk()}, {"code", "c" + std::to_string(cid)},
                        {"rtsp_url", "rtsp://127.0.0.1:8554/c" + std::to_string(cid)}, {"is_active", g.p(0.95)},
                        {"codec", "h264"}, {"width", g.p(0.9) ? json(1920) : g.junk()}, {"height", 1080},
                        {"fps", g.p(0.5) ? g.number() : json(10)}});
        for (int k = g.i(1, 8); k > 0; --k) {
            json cfg = json::object();
            for (int j = g.i(0, 10); j > 0; --j) cfg[g.pick(KEYS)] = g.p(0.6) ? g.number() : g.junk();
            if (g.p(0.8)) cfg["polygon"] = g.points(7);
            if (g.p(0.6)) cfg["line"] = g.points(3);
            if (g.p(0.4)) {
                json cl = json::array();
                for (int j = g.i(0, 3); j > 0; --j) cl.push_back(g.p(0.9) ? json(g.pick(CLASSES)) : g.junk());
                cfg["classes"] = cl;
            }
            if (g.p(0.3)) cfg["schedule"] = g.schedule();
            if (g.p(0.2)) cfg["anchor"] = "foot";
            const auto& types = rule_types();
            std::string type = g.p(0.97) ? types[static_cast<size_t>(g.i(0, static_cast<int>(types.size()) - 1))].type : "nope";
            json r = {{"id", rid++}, {"camera_id", cid}, {"type", type}, {"is_enabled", g.p(0.95)},
                      {"config", g.p(0.97) ? cfg : g.junk()}};
            if (g.p(0.1)) r["requires"] = g.p(0.5) ? json::array({"detect:person"}) : g.junk();
            rules.push_back(r);
        }
    }
    // the routed manifest (R1, ARCHITECTURE 2.1): coco6 person only, vehicle_det car / motorbike, fire_smoke frame
    // stage at 15 fps; sometimes the old single-detector set (a config from an older API) instead
    json models = g.p(0.8) ? json::parse(R"([
      {"id": "coco6_det", "type": "yolo_det", "stage": "frame", "files": {"8": "c.cix"}, "fps_max": 15,
       "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"], "provides": ["detect:person"]},
      {"id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": {"8": "v.cix"}, "fps_max": 20,
       "classes": ["car", "motorbike"], "provides": ["detect:car", "detect:motorbike"]},
      {"id": "head", "type": "yolo_det", "stage": "frame", "files": {"8": "h.cix"}, "classes": ["head", "head"],
       "class_quality": ["bad", "good"], "provides": ["detect:head"], "fps_max": 20},
      {"id": "pd", "type": "plate_det", "stage": "crop", "crop_of": ["car", "motorbike"], "files": {"1": "pd.cix"},
       "classes": ["plate"], "provides": ["plate:detect"]},
      {"id": "po", "type": "plate_ocr", "stage": "crop", "after": "pd", "files": {"1": "po.cix"}, "provides": ["plate:read"]},
      {"id": "fs", "type": "yolo_det", "stage": "frame", "fps_max": 15, "files": {"4": "fs.cix"}, "classes": ["fire", "smoke"],
       "provides": ["detect:fire", "detect:smoke"]},
      {"id": "fd", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"], "files": {"1": "f.cix"}, "provides": ["face:detect"]},
      {"id": "fe", "type": "embedding", "stage": "crop", "after": "fd", "output": {"dim": 8}, "files": {"1": "e.cix"}, "provides": ["face:embed"]}
    ])") : json::parse(R"([
      {"id": "coco", "type": "yolo_det", "stage": "frame", "files": {"8": "c.cix"},
       "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
       "provides": ["detect:person", "detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"]},
      {"id": "head", "type": "yolo_det", "stage": "frame", "files": {"8": "h.cix"}, "classes": ["head"], "provides": ["detect:head"]},
      {"id": "pd", "type": "yolo_det", "stage": "crop", "crop_of": ["car", "motorbike", "bus", "truck"], "files": {"1": "pd.cix"},
       "classes": ["plate"], "provides": ["plate:detect"]},
      {"id": "po", "type": "ocr_ctc", "stage": "crop", "after": "pd", "files": {"1": "po.cix"}, "provides": ["plate:read"]},
      {"id": "fs", "type": "yolo_det", "stage": "lowfps", "fps": 2, "files": {"4": "fs.cix"}, "classes": ["fire", "smoke"],
       "provides": ["detect:fire", "detect:smoke"]},
      {"id": "fd", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"], "files": {"1": "f.cix"}, "provides": ["face:detect"]},
      {"id": "fe", "type": "embedding", "stage": "crop", "after": "fd", "output": {"dim": 8}, "files": {"1": "e.cix"}, "provides": ["face:embed"]}
    ])");
    json emps = json::array();
    for (int e = 0; e < g.i(0, 4); ++e) {
        json vec = json::array();
        int dim = g.p(0.9) ? 8 : g.i(0, 12);
        for (int d = 0; d < dim; ++d) vec.push_back(g.p(0.95) ? json(g.u(-1, 1)) : g.junk());
        emps.push_back({{"id", 100 + e}, {"name", "E" + std::to_string(e)}, {"category", g.pick(std::vector<std::string>{"staff", "vip", "blacklist", "x"})},
                        {"department", g.p(0.5) ? json("Kho") : g.junk()}, {"embeddings", g.p(0.9) ? json::array({vec}) : g.junk()}});
    }
    json plates = json::array();
    for (int k = g.i(0, 4); k > 0; --k)
        plates.push_back({{"plate", g.p(0.8) ? json("30A12345") : g.junk()}, {"list", g.p(0.5) ? json("black") : g.junk()}});
    return {{"version", version}, {"cameras", cams}, {"rules", rules}, {"models", models}, {"employees", emps},
            {"plates", plates}, {"settings", g.p(0.5) ? json{{"events", {{"image", "person_crop"}}}} : g.junk()}};
}

std::string random_line(Gen& g, const std::vector<std::string>& cams, long long ts, std::map<std::string, int>& next_track) {
    std::string cam = cams.empty() ? "10" : g.pick(cams);
    int kind = g.i(0, 9);
    json m;
    if (kind <= 5) {
        json objs = json::array();
        for (int k = g.i(0, 25); k > 0; --k) {
            int& nt = next_track[cam];
            if (g.p(0.02)) nt++;
            json o = {{"x", g.coord()}, {"y", g.coord()}, {"w", g.p(0.9) ? json(g.u(0, 0.4)) : g.coord()},
                      {"h", g.p(0.9) ? json(g.u(0, 0.4)) : g.coord()}, {"cls", g.p(0.95) ? json(g.pick(CLASSES)) : g.junk()},
                      {"conf", g.p(0.9) ? json(g.u()) : g.junk()}, {"track", g.p(0.98) ? json(nt - g.i(0, 30)) : g.junk()},
                      {"held", g.p(0.05)}};
            if (g.p(0.7)) {
                o["cx"] = g.coord();
                o["cy"] = g.coord();
            }
            if (g.p(0.6)) {
                o["rx"] = g.coord();
                o["ry"] = g.coord();
                o["rw"] = g.coord();
                if (g.p(0.97)) o["rh"] = g.coord();
            }
            objs.push_back(o);
        }
        m = {{"t", "boxes"}, {"cam", cam}, {"ts", g.p(0.98) ? json(ts) : g.junk()}, {"w", g.p(0.9) ? json(1920) : g.junk()},
             {"h", g.p(0.9) ? json(1080) : json(0)}, {"objs", g.p(0.98) ? objs : g.junk()}};
    } else if (kind <= 8) {
        std::string ak = g.pick(std::vector<std::string>{"face_emb", "plate", "vehicle_attr", "x"});
        m = {{"t", "attr"}, {"cam", cam}, {"track", g.p(0.95) ? json(next_track[cam] - g.i(0, 30)) : g.junk()}, {"kind", ak},
             {"ts", g.p(0.8) ? json(ts) : g.junk()}};
        if (g.p(0.8)) m["cls"] = g.p(0.9) ? json(g.pick(CLASSES)) : g.junk();
        if (ak == "face_emb") {
            json vec = json::array();
            for (int d = g.p(0.9) ? 8 : g.i(0, 20); d > 0; --d) vec.push_back(g.p(0.97) ? json(g.u(-1, 1)) : g.junk());
            m["vec"] = vec;
            m["q"] = g.p(0.9) ? json(g.u()) : g.junk();
        } else {
            m["text"] = g.p(0.8) ? json(g.pick(std::vector<std::string>{"30A12345", "51G-999.99", "đ29x112345", "ıſ12A34567",
                                                                   "", "1", "\xff\xfe", "30A1234\xc3"}))
                                 : g.junk();
            m["conf"] = g.p(0.9) ? json(g.u()) : g.junk();
            if (g.p(0.5)) m["area"] = g.p(0.8) ? json(g.u(0, 5000)) : g.junk();
            if (g.p(0.5)) m["box"] = g.p(0.8) ? json{{"x", g.coord()}, {"y", g.coord()}, {"w", g.coord()}, {"h", g.coord()}} : g.junk();
            m["brand"] = g.junk();
        }
    } else {
        m = g.pick(std::vector<json>{{{"t", "camstate"}, {"cam", cam}, {"up", g.p(0.5)}, {"restarts", g.number()}},
                                     {{"t", "stat"}, {"per_cam", g.junk()}},
                                     {{"t", "models"}, {"loaded", g.junk()}, {"failed", g.junk()}},
                                     {{"t", "snap"}, {"req", g.junk()}, {"ok", true}, {"ts", g.junk()}}});
    }
    std::string line = m.dump(-1, ' ', false, json::error_handler_t::replace);  // raw bytes come from the mutations below
    if (g.p(0.08)) {  // byte mutations
        for (int k = g.i(1, 4); k > 0 && !line.empty(); --k) {
            size_t at = static_cast<size_t>(g.i(0, static_cast<int>(line.size()) - 1));
            switch (g.i(0, 2)) {
                case 0: line[at] = static_cast<char>(g.i(0, 255)); break;
                case 1: line.erase(at, 1); break;
                default: line.insert(at, 1, "{}[]\",:0e-"[g.i(0, 9)]);
            }
        }
    }
    return line;
}

long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string k;
    while (f >> k) {
        if (k == "VmRSS:") {
            long v;
            f >> v;
            return v;
        }
    }
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    double seconds = 600;
    unsigned long long seed = 1;
    std::string spool = "/tmp/aibox-core-fuzz";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--seconds") seconds = std::atof(argv[i + 1]);
        else if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
        else if (a == "--spool") spool = argv[i + 1];
    }
    log_set_level(LogLevel::Error);
    log_set_sink([](const std::string&) {});
    Gen g(seed);
    StubApi api;
    StubEngine eng;
    StubMqtt mq;
    Settings s;
    s.spool_dir = spool;
    Core core(s, &api, &eng, &mq, false);
    double clk = 0;
    core.clock = [&] { return clk; };
    long long events = 0, configs = 0, lines = 0, parse_err = 0, msg_err = 0, cfg_err = 0, poly = 0;
    core.event_sink = [&](const Event&) { ++events; };
    auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    long long ts = 1760000000000LL;
    std::map<std::string, int> next_track;
    long rss0 = rss_kb(), rss_mid = 0;
    auto t_mid = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds / 2);
    while (std::chrono::steady_clock::now() < t_end) {
        // polygon / line parsing on its own
        for (int k = 0; k < 20; ++k) {
            json raw = g.points(8);
            auto pg = polygon_or_none(raw);
            auto ln = line_or_none(raw);
            Point pt{g.u(-0.5, 1.5), g.u(-0.5, 1.5)};
            if (g.p(0.05)) pt.x = std::nan("");
            (void)in_polygon(pt, pg);
            if (ln) {
                (void)side(*ln, pt);
                (void)crossed(*ln, pt, {g.u(), g.u()});
            }
            ++poly;
        }
        api.cfg = random_config(g, static_cast<int>(configs));
        try {
            core.apply_config(api.cfg);
        } catch (const std::exception&) {
            ++cfg_err;  // Python raises there too (e.g. int(nan)); the core logs and keeps the previous config
        }
        ++configs;
        std::vector<std::string> cams;
        for (const auto& [k, _] : eng.cams) cams.push_back(k);
        int n = g.i(50, 600);
        for (int k = 0; k < n; ++k) {
            ts += g.p(0.98) ? g.i(0, 200) : -g.i(0, 5000);  // time jumps back sometimes
            clk = static_cast<double>(ts) / 1000.0;
            std::string line = random_line(g, cams, ts, next_track);
            ++lines;
            std::optional<Message> msg;
            try {
                msg = parse_line(line);
            } catch (const std::exception&) {
                ++parse_err;
                continue;
            }
            if (!msg) continue;
            try {
                core.on_message(*msg);
            } catch (const std::exception&) {
                ++msg_err;
            }
        }
        if (g.p(0.2)) {  // the counter thread / status thread work on the same state (spool, metrics)
            try {
                core.counters->flush(std::nullopt, g.p(0.5));
                (void)core.status();
            } catch (const std::exception&) {
                ++msg_err;
            }
        }
        if (!rss_mid && std::chrono::steady_clock::now() > t_mid) rss_mid = rss_kb();
    }
    long rss1 = rss_kb();
    std::printf("{\"seconds\": %.0f, \"configs\": %lld, \"lines\": %lld, \"events\": %lld, \"polygons\": %lld, "
                "\"parse_errors\": %lld, \"message_errors\": %lld, \"config_errors\": %lld, \"engine_cmds\": %lld, "
                "\"rss_kb_start\": %ld, \"rss_kb_mid\": %ld, \"rss_kb_end\": %ld}\n",
                seconds, configs, lines, events, poly, parse_err, msg_err, cfg_err, eng.sent, rss0, rss_mid, rss1);
    return 0;
}
