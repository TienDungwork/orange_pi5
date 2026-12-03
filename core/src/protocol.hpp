// Engine <-> core JSON-lines protocol (ARCHITECTURE §5; port of runner/aibox_runner/protocol.py).
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "geometry.hpp"
#include "util.hpp"

namespace aibox {

// Tracks are unique per camera *and class*.
struct TrackKey {
    std::string cls;
    int track = -1;
    bool operator<(const TrackKey& o) const { return cls < o.cls || (cls == o.cls && track < o.track); }
    bool operator==(const TrackKey& o) const { return track == o.track && cls == o.cls; }
    bool operator!=(const TrackKey& o) const { return !(*this == o); }
};

struct BBox {
    double x = 0, y = 0, w = 0, h = 0;
    json to_json() const { return {{"x", x}, {"y", y}, {"w", w}, {"h", h}}; }
    static std::optional<BBox> from_json(const json& j);
    bool operator==(const BBox& o) const { return x == o.x && y == o.y && w == o.w && h == o.h; }
};

struct Obj {
    double x = 0, y = 0, w = 0, h = 0;
    std::string cls = "object";
    double conf = 0;
    int track = -1;
    bool held = false;
    // head detector channel of this frame's box: true good (face usable) / false bad; none = no quality info
    std::optional<bool> good;
    // centre of the tracker's unsmoothed box (engine cx/cy); none = older engine -> centre of the displayed box
    std::optional<double> cx, cy;
    // this frame's detection box (engine rx..rh; none = held / older engine)
    std::optional<std::array<double, 4>> raw;
    // class of this frame's detection (engine "dcls"; the track keeps one class for its life in `cls`); none =
    // held / older engine. The aioc vehicle logic votes the class from it.
    std::optional<std::string> dcls;

    TrackKey key() const { return {cls, track}; }
    Point foot() const { return {x + w / 2.0, y + h}; }
    Point ground() const;
    Point anchor() const;  // the point rules test against lines / zones (unsmoothed box centre)
    Point center() const { return {x + w / 2.0, y + h / 2.0}; }
    BBox bbox() const;        // clamped displayed box
    BBox frame_bbox() const;  // this frame's detection box, else bbox()
};

struct Boxes {
    std::string cam;
    long long ts = 0;
    int w = 0, h = 0;
    std::vector<Obj> objs;
};

struct Attr {
    std::string cam;
    int track = -1;
    std::string kind;
    std::optional<std::string> cls;
    std::vector<float> vec;  // empty = none
    std::optional<std::string> text;
    std::optional<double> conf, q;
    std::optional<long long> ts;
    // face_emb: the engine's head crop (JPEG bytes, from base64 "jpg") the embedding was computed from; none = older
    // engine / not encoded
    std::optional<std::string> jpg;
    json raw;  // the message without "vec" and "jpg"
};

struct Snap {
    std::string req;
    bool ok = false;
    std::optional<std::string> path, error;
    std::optional<long long> ts;  // epoch ms of the snapped frame (same clock as boxes ts)
};

struct CamState {
    std::string cam;
    bool up = false;
    int restarts = 0;
    std::optional<std::string> error;
};

struct ModelsMsg {
    std::vector<std::string> loaded;
    std::map<std::string, std::string> failed;
};

struct Stat {
    json data;
};

struct Log {
    std::string level, msg;
};

struct EmbedResult {
    std::string req;
    bool ok = false;
    std::optional<std::vector<double>> vec;
    std::optional<std::string> error;
};

using Message = std::variant<Boxes, Attr, Snap, CamState, ModelsMsg, Stat, Log, EmbedResult>;

constexpr size_t MAX_LINE_BYTES = 64u << 20;  // longer lines are dropped
constexpr int MAX_DEPTH = 64;                    // deeper JSON is dropped
constexpr long long MAX_TS_MS = 100000000000000LL;

Obj parse_obj(const json& o);
// One stdout line -> message; nullopt for blank / non-JSON / unknown lines. Throws on malformed known messages
// (the engine reader logs "bad engine line"), like the Python port.
std::optional<Message> parse_line(const std::string& line);

}  // namespace aibox
