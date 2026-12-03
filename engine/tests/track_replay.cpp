// Replay detections recorded with `aibox-engine --dump-dets <dir>` through the engine's tracking stage
// (track_stage.hpp: tracker, min hits, hold, display hysteresis, smoothing, class merging) with any settings, so
// trackers can be compared on identical input. Writes engine "boxes" messages (the engine's stdout format).
//
// --rec <engine.jsonl>: the engine output recorded in the same run (boxes + attr messages, one boxes message per
// dumped frame). The output is then that recording with every boxes message replaced by the replayed frame and every
// attr (plate read, ...) moved to the replayed track holding the recorded track's detection box on that frame (crops
// are cut from the detection box); attrs without one are dropped. That is input for aibox-core-replay.
//
//   g++ -std=c++17 -O2 -Iengine/src -Iengine/third_party engine/tests/track_replay.cpp -o track_replay
//   track_replay [--tracker byte|ocsort] [--track-high 0.3] [--track-low 0.1] [--track-new 0.5] [--track-match 0.8]
//                [--track-buffer 30] [--min-hits 3] [--hold-frames 8] [--track-merge car,motorbike,...|none]
//                [--track-merge-iou 0.6] [--conf 0.5] [--rec engine.jsonl] <cam.jsonl> <out.jsonl>
//
// Dump lines: {"t":mono ms,"ts":epoch ms,"w","h","k":"<model>","c":[class names],"d":[[x1,y1,x2,y2,score,ch],...]};
// older dumps (one line per tracker, "k":"<model>/<class>", 5-value detections) are read too.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"
#include "ocsort.hpp"
#include "track_stage.hpp"

using json = nlohmann::json;
using namespace aibox;

namespace aibox {
std::atomic<bool> g_stop{false};
Options g_opts;
const Options& opts() { return g_opts; }
void emit(const json&) {}

template <>
struct TrackerOf<oc::OCSort> {
    static std::unique_ptr<oc::OCSort> make(const Options& o) {
        oc::Params p;
        p.det_thresh = o.track.track_high_thresh;
        p.low_thresh = o.track.track_low_thresh;
        p.new_thresh = o.track.new_track_thresh;
        p.max_age = o.track.track_buffer;
        return std::make_unique<oc::OCSort>(p);
    }
};
}  // namespace aibox

namespace {

struct Frame {  // one dumped frame: every model's detections
    double t = 0;
    long long ts = 0;
    int w = 0, h = 0;
    std::map<std::string, std::pair<std::vector<std::string>, std::vector<Det>>> models;  // model -> classes, dets
};

struct Out {  // replayed objects of a frame (normalised raw boxes, for moving attrs)
    json objs = json::array();
    std::vector<std::pair<std::array<double, 4>, json>> live;  // raw box (x, y, w, h normalised) -> {track, cls}
};

std::vector<Frame> read_dump(const std::string& path) {
    std::vector<Frame> fr;
    std::map<std::string, std::vector<std::string>> old_classes;  // old format: model -> class names seen
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        json j;
        try { j = json::parse(line); } catch (...) { continue; }
        const double t = j["t"].get<double>();
        std::string model = j["k"].get<std::string>(), cls;
        const bool old = !j.contains("c");
        if (old) {
            const auto sl = model.find('/');
            cls = model.substr(sl + 1);
            model = model.substr(0, sl);
        }
        if (fr.empty() || fr.back().t != t) {
            fr.emplace_back();
            fr.back().t = t;
        }
        Frame& f = fr.back();
        f.ts = j.value("ts", 0LL);
        f.w = j["w"].get<int>();
        f.h = j["h"].get<int>();
        auto& [classes, dets] = f.models[model];
        if (old) {
            auto& names = old_classes[model];
            int ch = int(std::find(names.begin(), names.end(), cls) - names.begin());
            if (ch == int(names.size())) names.push_back(cls);
            classes = names;
            for (auto& d : j["d"]) dets.push_back({d[0], d[1], d[2], d[3], d[4], ch});
        } else {
            classes = j["c"].get<std::vector<std::string>>();
            for (auto& d : j["d"]) dets.push_back({d[0], d[1], d[2], d[3], d[4], d[5].get<int>()});
        }
    }
    return fr;
}

double iou_xywh(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    const double iw = std::max(0.0, std::min(a[0] + a[2], b[0] + b[2]) - std::max(a[0], b[0]));
    const double ih = std::max(0.0, std::min(a[1] + a[3], b[1] + b[3]) - std::max(a[1], b[1]));
    const double u = a[2] * a[3] + b[2] * b[3] - iw * ih;
    return u > 0 ? iw * ih / u : 0.0;
}

template <class Tracker>
std::vector<Out> replay(const std::vector<Frame>& frames, float conf, double& track_us) {
    const Options& o = opts();
    std::map<std::string, TrackStage<Tracker>> stages;
    std::vector<Out> outs;
    for (const Frame& f : frames) {
        Out out;
        for (auto& [model, cd] : f.models) {
            const auto& [classes, dets] = cd;
            auto it = stages.try_emplace(model, o).first;
            const auto t0 = std::chrono::steady_clock::now();
            auto objs = it->second.step(dets, classes, nullptr, f.t, conf, f.w, f.h);
            track_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            for (auto& ob : objs) {
                const std::string& cls = classes[size_t(ob.cls)];
                const auto& r = ob.raw;
                if (!ob.held)
                    out.live.push_back({{r[0] / f.w, r[1] / f.h, (r[2] - r[0]) / f.w, (r[3] - r[1]) / f.h},
                                        {{"track", ob.track}, {"cls", cls}}});
                out.objs.push_back(track_json(ob, cls, f.w, f.h));
            }
        }
        outs.push_back(std::move(out));
    }
    return outs;
}

}  // namespace

int main(int argc, char** argv) {
    Options& o = g_opts;
    std::string tracker = "byte", rec;
    float conf = 0.5f;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--tracker") tracker = next();
        else if (a == "--track-high") o.track.track_high_thresh = std::stof(next());
        else if (a == "--track-low") o.track.track_low_thresh = std::stof(next());
        else if (a == "--track-new") o.track.new_track_thresh = std::stof(next());
        else if (a == "--track-match") o.track.match_thresh = std::stof(next());
        else if (a == "--track-buffer") o.track.track_buffer = std::stoi(next());
        else if (a == "--min-hits") o.min_hits = std::max(1, std::stoi(next()));
        else if (a == "--hold-frames") o.hold_frames = std::max(0, std::stoi(next()));
        else if (a == "--track-merge") o.track_merge = split_list(next());
        else if (a == "--track-merge-iou") o.track_merge_iou = std::stof(next());
        else if (a == "--conf") conf = std::stof(next());
        else if (a == "--rec") rec = next();
        else pos.push_back(a);
    }
    if (pos.size() != 2 || (tracker != "byte" && tracker != "ocsort")) {
        std::fprintf(stderr, "usage: %s [options, see the source] <cam.jsonl> <out.jsonl>\n", argv[0]);
        return 1;
    }
    const auto frames = read_dump(pos[0]);
    double track_us = 0;
    const auto outs = tracker == "byte" ? replay<bt::BYTETracker>(frames, conf, track_us)
                                        : replay<oc::OCSort>(frames, conf, track_us);
    std::ofstream out(pos[1]);
    if (rec.empty()) {
        for (size_t i = 0; i < outs.size(); ++i)
            out << json{{"t", "boxes"}, {"cam", "1"}, {"ts", frames[i].ts ? frames[i].ts : (long long)frames[i].t},
                        {"w", frames[i].w}, {"h", frames[i].h}, {"objs", outs[i].objs}}.dump() << "\n";
    } else {
        std::vector<json> msgs;
        std::map<long long, size_t> frame_of_ts;  // recorded boxes ts -> frame index
        {
            std::ifstream in(rec);
            std::string line;
            while (std::getline(in, line)) {
                json j;
                try { j = json::parse(line); } catch (...) { continue; }
                if (j.value("t", "") == "boxes") frame_of_ts[j["ts"].get<long long>()] = frame_of_ts.size();
                msgs.push_back(std::move(j));
            }
        }
        if (frame_of_ts.size() != outs.size())
            std::fprintf(stderr, "warning: %zu recorded boxes messages, %zu dumped frames\n", frame_of_ts.size(), outs.size());
        std::vector<json> rec_objs;  // recorded objects per frame
        long moved = 0, dropped = 0;
        for (const json& m : msgs) {
            if (m.value("t", "") == "boxes") {
                const size_t i = rec_objs.size();
                rec_objs.push_back(m["objs"]);
                if (i >= outs.size()) break;
                json b = m;
                b["objs"] = outs[i].objs;
                out << b.dump() << "\n";
                continue;
            }
            if (m.value("t", "") != "attr") { out << m.dump() << "\n"; continue; }
            auto fi = frame_of_ts.find(m.value("ts", 0LL));
            std::optional<std::array<double, 4>> box;
            if (fi != frame_of_ts.end() && fi->second < rec_objs.size())
                for (const json& ob : rec_objs[fi->second])
                    if (ob.value("track", -1) == m.value("track", -2) && ob.value("cls", "") == m.value("cls", "") &&
                        ob.contains("rx"))
                        box = std::array<double, 4>{ob["rx"], ob["ry"], ob["rw"], ob["rh"]};
            const json* best = nullptr;
            double best_iou = 0.5;
            if (box && fi->second < outs.size())
                for (auto& [rb, id] : outs[fi->second].live)
                    if (const double v = iou_xywh(*box, rb); v >= best_iou) { best_iou = v; best = &id; }
            if (!best) { ++dropped; continue; }
            json a = m;
            a["track"] = (*best)["track"];
            a["cls"] = (*best)["cls"];
            out << a.dump() << "\n";
            ++moved;
        }
        std::fprintf(stderr, "attrs: %ld moved, %ld dropped (no replayed track on the detection)\n", moved, dropped);
    }
    std::fprintf(stderr, "%s: %zu frames, tracking %.1f us/frame\n", tracker.c_str(), frames.size(),
                 track_us / double(std::max<size_t>(1, frames.size())));
    return 0;
}
