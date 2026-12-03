// aibox-core-replay: feed a recorded engine stdout (JSON lines) through the real Core (config planning, rules,
// skip_crop / crop_only sync, LiveView labels) with a stub API / engine / MQTT, and print every decision as JSON
// lines. tools/replay_py.py prints the same lines from the Python runner; tools/compare_replay.py diffs them.
//   aibox-core-replay --config cfg.json --input engine.jsonl [--spool DIR] > cpp.jsonl
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <unistd.h>

#include <set>

#include "core.hpp"

using namespace aibox;

namespace {

struct ReplayClock {
    double now = 0;
};

class StubApi : public IApi {
public:
    explicit StubApi(json cfg) : cfg_(std::move(cfg)) {}
    json get_config() override { return cfg_; }
    void post_status(const json&) override {}
    json post_event(const json&) override { return json::object(); }
    json post_counters(const json&) override { return json::object(); }
    json post_attendance(const json&) override { return json::object(); }
    std::vector<json> pending_faces() override { return {}; }
    json post_face_embeddings(const json&) override { return json::object(); }
    std::string get_bytes(const std::string&) override { return ""; }

private:
    json cfg_;
};

class StubEngine : public IEngine {
public:
    std::map<std::string, json> models, cams;
    std::vector<json> sent;
    void apply(const std::map<std::string, json>& m, const std::map<std::string, json>& c) override {
        models = m;
        cams = c;
    }
    std::set<std::string> camera_ids() override {
        std::set<std::string> out;
        for (const auto& [k, _] : cams) out.insert(k);
        return out;
    }
    bool send(const json& cmd) override {
        sent.push_back(cmd);
        return true;
    }
    std::optional<Message> request(const json&, double) override { return std::nullopt; }
    void send_snap(const std::string& cam, const std::string& req) override {
        sent.push_back({{"cmd", "snap"}, {"id", cam}, {"req", req}});
    }
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string& req) override { sent.push_back({{"cmd", "discard"}, {"req", req}}); }
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};

class RecordingMqtt : public IMqttBus {
public:
    std::vector<json> out;
    std::vector<std::string> raw;
    std::string metadata_topic(const std::string& cid) override { return "aibox/camera/" + cid + "/metadata"; }
    void publish(const std::string&, const std::string& body, int) override {
        raw.push_back(body);
        out.push_back(json::parse(body));
    }
    bool connected() override { return true; }
    long long published() override { return static_cast<long long>(out.size()); }
    long long dropped() override { return 0; }
};

bool g_quiet = false;  // --quiet: no decision lines (soak runs measure memory only)
void print(const json& j) {
    if (!g_quiet) std::cout << dumps(j) << "\n";
}

long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string k;
    while (f >> k)
        if (k == "VmRSS:") {
            long v = -1;
            f >> v;
            return v;
        }
    return -1;
}

json sorted_keys(const std::vector<TrackKey>& keys) {  // [[cls, track], ...] sorted like Python sorted(list)
    std::vector<TrackKey> ks(keys);
    std::sort(ks.begin(), ks.end());
    json out = json::array();
    for (const auto& k : ks) out.push_back({k.cls, k.track});
    return out;
}

json event_json(const Event& ev, long long i) {
    return {{"k", "event"},
            {"i", i},
            {"source_event_id", source_event_id(ev)},
            {"rule_id", ev.rule_id},
            {"rule_type", ev.rule_type},
            {"event_type", ev.event_type},
            {"severity", ev.severity},
            {"title", ev.title},
            {"camera_id", ev.camera_id},
            {"track", ev.track ? json(*ev.track) : json()},
            {"cls", ev.cls ? json(*ev.cls) : json()},
            {"ts", ev.ts},
            {"conf", ev.conf},
            {"label", ev.label ? json(*ev.label) : json()},
            {"notify", ev.notify},
            {"crop", ev.crop},
            {"bbox", ev.bbox ? ev.bbox->to_json() : json()},
            {"extra", ev.extra},
            {"shot", ev.shot ? json(*ev.shot) : json()},
            {"keys", sorted_keys(ev.keys)},
            {"plate_ts", ev.plate_ts ? json(*ev.plate_ts) : json()},
            {"plate_box", ev.plate_box ? ev.plate_box->to_json() : json()},
            {"image_max_w", ev.image_max_w ? json(*ev.image_max_w) : json()},
            {"line", ev.line ? json{{ev.line->first.x, ev.line->first.y}, {ev.line->second.x, ev.line->second.y}} : json()}};
}

}  // namespace

int main(int argc, char** argv) {
    long long rss_every = 0;  // --rss-every N: {"lines", "ts", "rss_kb", "tracks"} on stderr every N input lines
    std::string cfg_path, input, spool = "/tmp/aibox-core-replay", mem_out;
    double mem_every_s = 10;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--config") cfg_path = argv[i + 1];
        else if (a == "--input") input = argv[i + 1];
        else if (a == "--spool") spool = argv[i + 1];
        else if (a == "--quiet") g_quiet = std::string(argv[i + 1]) == "1";
        else if (a == "--rss-every") rss_every = std::atoll(argv[i + 1]);
        else if (a == "--mem-out") mem_out = argv[i + 1];
        else if (a == "--mem-every") mem_every_s = std::atof(argv[i + 1]);
    }
    if (cfg_path.empty() || input.empty()) {
        std::fprintf(stderr, "usage: aibox-core-replay --config cfg.json --input engine.jsonl [--spool DIR]\n");
        return 2;
    }
    log_set_level(LogLevel::Warning);
    log_set_sink([](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); });
    std::string text;
    if (!read_file(cfg_path, text)) {
        std::fprintf(stderr, "cannot read %s\n", cfg_path.c_str());
        return 1;
    }
    json cfg = json::parse(text);
    StubApi api(cfg);
    StubEngine eng;
    RecordingMqtt mq;
    Settings s;
    s.spool_dir = spool;
    s.models_dir = "/var/lib/aibox/models";
    Core core(s, &api, &eng, &mq, false);
    ReplayClock clk;
    core.clock = [&] { return clk.now; };
    long long idx = -1;
    core.event_sink = [&](const Event& ev) { print(event_json(ev, idx)); };
    core.apply_config(cfg);
    {
        json cams = json::object(), models = json::object();
        for (const auto& [k, v] : eng.cams) cams[k] = v;
        for (const auto& [k, v] : eng.models) models[k] = v;
        print({{"k", "apply"}, {"cams", cams}, {"models", models}});
    }
    std::map<std::string, std::pair<std::string, json>> last_dec;
    // soak: RSS + per-track state sizes every mem_every_s of simulated time (to a separate file)
    std::unique_ptr<FILE, int (*)(FILE*)> mem(mem_out.empty() ? nullptr : std::fopen(mem_out.c_str(), "w"), &std::fclose);
    double last_mem = -1e18;
    long page = sysconf(_SC_PAGESIZE);
    auto mem_sample = [&](long long lines) {
        long size = 0, resident = 0;
        std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen("/proc/self/statm", "r"), &std::fclose);
        if (f && std::fscanf(f.get(), "%ld %ld", &size, &resident) != 2) resident = 0;
        json st = json::object();
        size_t tracks = 0, votes = 0, decided = 0, fired = 0, hist = 0, hist_boxes = 0, first = 0;
        std::lock_guard<std::recursive_mutex> lk(core.mu());
        for (const auto& [cam, rs] : core.rule_sets) {
            auto h = rs->history_size();
            hist += h[0];
            hist_boxes += h[1];
            first += h[2];
            for (const FaceVoting* r : rs->face_rules) {
                tracks += r->seen.size();
                votes += r->votes.size() + r->vote_t.size() + r->qual.size() + r->best.size();
                decided += r->decided.size();
                fired += r->fired_as.size();
            }
        }
        std::fprintf(mem.get(),
                     "{\"t_s\":%.0f,\"lines\":%lld,\"rss_kb\":%ld,\"tracks\":%zu,\"vote_entries\":%zu,\"decided\":%zu,"
                     "\"fired_as\":%zu,\"history_frames\":%zu,\"history_boxes\":%zu,\"first_seen\":%zu}\n",
                     clk.now, lines, resident * page / 1024, tracks, votes, decided, fired, hist, hist_boxes, first);
        std::fflush(mem.get());
    };
    std::ifstream in(input);
    std::string line;
    while (std::getline(in, line)) {
        ++idx;
        if (rss_every > 0 && idx % rss_every == 0) {
            size_t state = 0;  // per-track state still held by the rules (seen tracks)
            {
                std::lock_guard<std::recursive_mutex> lk(core.mu());
                for (const auto& [cam, rs] : core.rule_sets) {
                    for (const auto& r : rs->rules) state += r->state_size();
                    state += rs->vehicle_attrs.size();  // the camera's vehicle attributes (tracks, links, vehicles)
                }
            }
            std::fprintf(stderr, "{\"lines\": %lld, \"sim_s\": %.0f, \"rss_kb\": %ld, \"track_state\": %zu}\n", idx, clk.now,
                         rss_kb(), state);
        }
        std::optional<Message> msg;
        try {
            msg = parse_line(line);
        } catch (const std::exception& e) {
            print({{"k", "bad_line"}, {"i", idx}});
            continue;
        }
        if (!msg) continue;
        if (const auto* b = std::get_if<Boxes>(&*msg)) {
            clk.now = static_cast<double>(b->ts) / 1000.0;
            if (mem && clk.now - last_mem >= mem_every_s) {
                last_mem = clk.now;
                mem_sample(idx);
            }
        }
        if (const auto* a = std::get_if<Attr>(&*msg))
            if (a->ts) clk.now = static_cast<double>(*a->ts) / 1000.0;
        eng.sent.clear();
        mq.out.clear();
        mq.raw.clear();
        core.on_message(*msg);
        for (const auto& cmd : eng.sent) print({{"k", "engine"}, {"i", idx}, {"cmd", cmd}});
        for (const auto& p : mq.out) {
            json boxes = json::array();
            for (const auto& b : p["bounding_boxes"])
                boxes.push_back({b["track_id"], b["label"], b["color"], b.contains("identity") ? b["identity"] : json()});
            json texts = json::array(), shapes = json::array();
            for (const auto& t : p["texts"]) texts.push_back(t["text"]);
            for (const auto& sh : p["polygons"]) shapes.push_back({sh["rule_id"], sh["label"], sh["color"]});
            print({{"k", "lv"}, {"i", idx}, {"cam", p["camera_id"]}, {"alert", p["alert"]}, {"boxes", boxes},
                   {"texts", texts}, {"shapes", shapes}});
        }
        for (const auto& body : mq.raw) print({{"k", "lvraw"}, {"i", idx}, {"s", body}});  // the exact MQTT bytes
        std::lock_guard<std::recursive_mutex> lk(core.mu());
        for (const auto& [cam, rs] : core.rule_sets)
            for (const FaceVoting* r : rs->face_rules)
                for (const auto& [key, d] : r->decided) {
                    std::string k = cam + "|" + py_str(r->id) + "|" + key.cls + "|" + std::to_string(key.track);
                    std::string st = py_str(get_or_null(d, "status"));
                    json eid = get_or_null(d, "employee_id");
                    auto it = last_dec.find(k);
                    if (it != last_dec.end() && it->second.first == st && it->second.second == eid) continue;
                    last_dec[k] = {st, eid};
                    print({{"k", "decided"}, {"i", idx}, {"cam", cam}, {"rule_id", r->id}, {"cls", key.cls},
                           {"track", key.track}, {"status", st}, {"employee_id", eid}, {"name", get_or_null(d, "name")}, {"d", d}});
                }
    }
    json recs = json::object();
    for (const auto& [k, v] : core.attendance->records_copy()) recs[k] = v;
    print({{"k", "attendance"}, {"records", recs}});
    for (const auto& it : core.counters->take(std::nullopt, true)) print({{"k", "counters"}, {"item", it}});
    return 0;
}
