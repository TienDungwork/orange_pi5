// Robustness harness: mutated engine lines, runtime configs and JPEG snapshots through the parser and the whole
// core (planning, rules, LiveView, engine sync, event images). Anything may be rejected (exception -> logged and
// skipped, exactly like the engine reader / config loop do), nothing may crash or trip a sanitizer.
//   aibox-core-fuzz [seconds=60] [seed=1]          random mutation loop (any compiler)
//   aibox-core-libfuzzer [libFuzzer flags]         -DAIBOX_CORE_LIBFUZZER=ON with clang: coverage-guided, input = 1 line
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>

#include "annotate.hpp"
#include "core.hpp"
#include "image.hpp"

using namespace aibox;

namespace {

class NullApi : public IApi {
public:
    json cfg = json::object();
    json get_config() override { return cfg; }
    void post_status(const json&) override {}
    json post_event(const json&) override { return {}; }
    json post_counters(const json&) override { return {}; }
    json post_attendance(const json&) override { return {}; }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return {}; }
    std::string get_bytes(const std::string&) override { return ""; }
};

class NullEngine : public IEngine {
public:
    size_t sent = 0;
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {"3", "4"}; }
    bool send(const json& cmd) override {
        sent += dumps(cmd).size() > 0;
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

class NullMqtt : public IMqttBus {
public:
    std::string metadata_topic(const std::string& c) override { return c; }
    void publish(const std::string&, const std::string& body, int) override { (void)body.size(); }
    bool connected() override { return false; }
    long long published() override { return 0; }
    long long dropped() override { return 0; }
};

const char* SEED_LINES[] = {
    R"({"t":"boxes","cam":"3","ts":1760000000123,"w":1920,"h":1080,"objs":[{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"cls":"person","conf":0.82,"track":17,"held":false,"cx":0.12,"cy":0.3,"rx":0.1,"ry":0.2,"rw":0.05,"rh":0.2}]})",
    R"({"t":"boxes","cam":"4","ts":1760000000200,"w":2560,"h":1440,"objs":[{"x":0.4,"y":0.4,"w":0.04,"h":0.06,"cls":"head","conf":0.9,"track":3}]})",
    R"({"t":"attr","cam":"3","track":17,"cls":"person","kind":"face_emb","vec":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8],"q":0.9,"ts":1760000000150})",
    R"({"t":"attr","cam":"4","track":3,"cls":"head","kind":"face_emb","vec":[0.5,0.5,0.5,0.5,0.0,0.0,0.0,0.0],"q":0.1})",
    R"({"t":"attr","cam":"7","track":4,"kind":"plate","text":"30A12345","conf":0.93,"box":{"x":0.1,"y":0.1,"w":0.1,"h":0.05}})",
    R"({"t":"snap","req":"ev-123","path":"/nonexistent/ev-123.jpg","ok":true,"ts":1760000000300})",
    R"({"t":"camstate","cam":"3","up":true,"restarts":2,"error":"x"})",
    R"({"t":"models","loaded":["person_det"],"failed":{"vehicle_det":"file not found"}})",
    R"({"t":"stat","decoded_fps":320.1,"per_cam":{"3":{"proc":10,"dec":10}}})",
    R"({"t":"log","level":"warn","msg":"x"})",
    R"({"t":"embed","req":"face-1","ok":true,"vec":[1,2]})",
};

json seed_config() {
    json emb = json::array({0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8});
    return json::parse(R"({"version": 1,
      "cameras": [{"id": 3, "code": "c3", "rtsp_url": "rtsp://x/3", "is_active": true, "codec": "h264", "width": 1920, "height": 1080, "fps": 10},
                  {"id": "4", "rtsp_url": "rtsp://x/4", "is_active": true}],
      "rules": [{"id": 1, "camera_id": 3, "type": "face_recognition", "is_enabled": true, "config": {"alert_on": "all", "min_votes": 1}},
                {"id": 2, "camera_id": 3, "type": "face_attendance", "is_enabled": true, "config": {"polygon": [[0,0],[1,0],[1,1],[0,1]], "schedule": [{"days": [0,1,2,3,4,5,6], "start": "00:00", "end": "24:00"}]}},
                {"id": 3, "camera_id": "4", "type": "unauthorized_person", "is_enabled": true, "config": {"polygon": [[0.1,0.1],[0.9,0.1],[0.9,0.9]], "allowed_departments": ["Kho"]}},
                {"id": 4, "camera_id": 3, "type": "plate_recognition", "is_enabled": true, "config": {"polygon": [[0,0],[1,0],[1,1]]}}],
      "models": [{"id": "coco6_det", "type": "yolo_det", "classes": ["person","car"], "provides": ["detect:person","detect:car"]},
                 {"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person","head"], "provides": ["face:detect"]},
                 {"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "provides": ["face:embed"]}],
      "employees": [{"id": 11, "name": "A", "code": "NV1", "category": "vip", "embeddings": []},
                    {"id": "12", "name": "B", "department": "Kho", "embeddings": []}],
      "settings": {"events": {"image": "person_crop", "crop_max_side": 300}}})")
        .patch(json::array({{{"op", "add"}, {"path", "/employees/0/embeddings/-"}, {"value", emb}}}));
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    uint64_t u(uint64_t n) { return n ? g() % n : 0; }
    bool coin(int pct) { return static_cast<int>(u(100)) < pct; }
};

json random_value(Rng& r, int depth = 0) {
    switch (r.u(depth > 3 ? 9 : 11)) {
        case 0: return nullptr;
        case 1: return r.coin(50);
        case 2: return static_cast<long long>(r.g());
        case 3: return -static_cast<long long>(r.u(1000));
        case 4: return std::ldexp(static_cast<double>(r.u(1000)) - 500.0, static_cast<int>(r.u(2000)) - 1000);
        case 5: return std::numeric_limits<double>::infinity();
        case 6: return std::string(r.u(64), static_cast<char>('a' + r.u(26)));
        case 7: return "\xc3\x28\xff\xfe";  // invalid UTF-8
        case 8: return r.u(2) ? 0.5 : 1e308;
        case 9: {
            json a = json::array();
            for (uint64_t i = 0, n = r.u(5); i < n; ++i) a.push_back(random_value(r, depth + 1));
            return a;
        }
        default: {
            json o = json::object();
            for (uint64_t i = 0, n = r.u(4); i < n; ++i) o[std::string(1, static_cast<char>('a' + r.u(26)))] = random_value(r, depth + 1);
            return o;
        }
    }
}

// structural mutation: replace / delete values anywhere in the document
void mutate_json(json& j, Rng& r, int depth = 0) {
    if (j.is_object() && !j.empty()) {
        for (auto it = j.begin(); it != j.end();) {
            if (r.coin(6)) {
                it = j.erase(it);
                continue;
            }
            if (r.coin(8))
                it.value() = random_value(r);
            else if (depth < 6)
                mutate_json(it.value(), r, depth + 1);
            ++it;
        }
    } else if (j.is_array() && !j.empty()) {
        for (auto& v : j) {
            if (r.coin(8))
                v = random_value(r);
            else if (depth < 6)
                mutate_json(v, r, depth + 1);
        }
        if (r.coin(5)) j.push_back(random_value(r));
    }
}

std::string mutate_text(std::string s, Rng& r) {
    switch (r.u(6)) {
        case 0: s.resize(r.u(s.size() + 1)); break;  // truncated
        case 1:
            for (int i = 0, n = static_cast<int>(r.u(8)); i < n && !s.empty(); ++i)
                s[r.u(s.size())] = static_cast<char>(r.u(256));
            break;
        case 2: s.insert(r.u(s.size() + 1), r.coin(50) ? "NaN" : "1e99999"); break;
        case 3: s = std::string(r.u(300), '[') + s; break;  // deep nesting
        case 4: s += std::string(r.u(4096), static_cast<char>(r.u(256))); break;
        default: s.insert(r.u(s.size() + 1), std::string(r.u(16), ','));
    }
    return s;
}

struct Harness {
    NullApi api;
    NullEngine eng;
    NullMqtt mq;
    std::unique_ptr<Core> core;
    size_t events = 0, rejected = 0, lines = 0, configs = 0, images = 0;
    std::string spool;

    explicit Harness(const std::string& sp) : spool(sp) { reset(seed_config()); }
    void reset(const json& cfg) {
        core.reset();
        Settings s;
        s.spool_dir = spool;
        core = std::make_unique<Core>(s, &api, &eng, &mq, false);
        core->event_sink = [this](const Event& ev) {
            ++events;
            (void)source_event_id(ev);
        };
        apply(cfg);
    }
    void apply(const json& cfg) {
        ++configs;
        try {
            core->apply_config(cfg);
        } catch (const std::exception&) {
            ++rejected;
        }
    }
    void line(const std::string& l) {
        ++lines;
        try {
            auto m = parse_line(l);
            if (m) core->on_message(*m);
        } catch (const std::exception&) {
            ++rejected;
        }
    }
};

}  // namespace

#ifdef AIBOX_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static Harness h("/tmp/aibox-core-libfuzzer");
    static bool init = [] {
        log_set_level(LogLevel::Error);
        log_set_sink([](const std::string&) {});
        return true;
    }();
    (void)init;
    std::string s(reinterpret_cast<const char*>(data), size);
    if (!s.empty() && s[0] == 'C') {  // inputs starting with 'C' are runtime configs
        json cfg = json::parse(s.substr(1), nullptr, false);
        if (!cfg.is_discarded()) h.apply(cfg);
    } else {
        h.line(s);
    }
    if (h.lines % 20000 == 0) h.reset(seed_config());
    return 0;
}
#else
int main(int argc, char** argv) {
    double seconds = argc > 1 ? std::atof(argv[1]) : 60.0;
    uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
    log_set_level(LogLevel::Error);
    log_set_sink([](const std::string&) {});  // millions of "bad line" logs
    Rng r(seed);
    Harness h("/tmp/aibox-core-fuzz");
    std::string jpeg = jpeg_encode(Image(320, 180, Rgb{10, 20, 30}), 80);
    double end = mono_s() + seconds;
    long long ts = 1760000000000LL;
    size_t iter = 0;
    while (mono_s() < end) {
        ++iter;
        uint64_t kind = r.u(100);
        if (kind < 70) {  // engine line: valid seed, structurally or textually mutated
            json j = json::parse(SEED_LINES[r.u(sizeof SEED_LINES / sizeof *SEED_LINES)]);
            if (j.contains("ts") && r.coin(80)) j["ts"] = (ts += static_cast<long long>(r.u(200)));
            if (j.contains("track") && r.coin(70)) j["track"] = static_cast<int>(r.u(50));
            if (j.contains("objs") && r.coin(70))
                for (auto& o : j["objs"]) o["track"] = static_cast<int>(r.u(50));
            if (r.coin(50)) mutate_json(j, r);
            std::string l = j.dump(-1, ' ', false, json::error_handler_t::replace);
            if (r.coin(30)) l = mutate_text(l, r);
            h.line(l);
        } else if (kind < 75) {  // runtime config with wrong types / missing fields
            json cfg = seed_config();
            mutate_json(cfg, r);
            h.apply(cfg);
            if (r.coin(10)) h.apply(random_value(r));
        } else if (kind < 80) {  // JPEG snapshots: truncated / corrupted, random boxes
            ++h.images;
            std::string data = jpeg;
            if (r.coin(70)) data = mutate_text(data, r);
            Event ev;
            ev.title = "x";
            ev.ts = ts;
            ev.bbox = BBox{std::ldexp(static_cast<double>(r.u(200)), -7) - 0.2, std::ldexp(static_cast<double>(r.u(200)), -7) - 0.2,
                           std::ldexp(static_cast<double>(r.u(200)), -7), std::ldexp(static_cast<double>(r.u(200)), -7)};
            ev.label = std::string(r.u(40), 'A');
            ev.polygon = std::vector<Point>{{0, 0}, {1, 0}, {0.5, 1}};
            ev.image_max_w = r.coin(50) ? std::optional<int>(static_cast<int>(r.u(400))) : std::nullopt;
            (void)annotate(data, ev);
            (void)head_crop(data, *ev.bbox);
            (void)plate_crop(data, *ev.bbox);
            (void)object_crop(data, *ev.bbox, ev.label, 88, static_cast<int>(r.u(500)) + 1);
        } else {  // raw garbage
            std::string g(r.u(256), '\0');
            for (auto& c : g) c = static_cast<char>(r.u(256));
            if (r.coin(50)) g = "{" + g;
            h.line(g);
        }
        if (iter % 20000 == 0) {
            (void)h.core->status();
            h.reset(seed_config());
        }
    }
    std::printf("fuzz: %zu iterations in %.0f s (seed %llu): %zu lines, %zu configs, %zu images, %zu events, %zu rejected\n",
                iter, seconds, static_cast<unsigned long long>(seed), h.lines, h.configs, h.images, h.events, h.rejected);
    return 0;
}
#endif
