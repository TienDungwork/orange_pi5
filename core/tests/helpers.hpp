// Test helpers mirroring runner/tests/conftest.py and the _unit / _ctx / _face helpers of the runner tests.
#pragma once

#include <unistd.h>

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <doctest.h>
#include "rules/camera_rules.hpp"
#include "rules/face.hpp"
#include "control_plane.hpp"
#include "counters.hpp"
#include "rules/analytics.hpp"
#include "rules/counting.hpp"
#include "rules/people.hpp"
#include "rules/plates.hpp"
#include "rules/traffic.hpp"
#include "rules/zone.hpp"
#include "unit_vectors.hpp"

namespace t {

using namespace aibox;

constexpr long long T0 = 1760000000000LL;  // epoch ms

// box whose centre (the point rules test) is (x, y)
inline Obj person(int track, double x = 0.5, double y = 0.5, double w = 0.05, double h = 0.2, double conf = 0.9,
                  bool held = false, const std::string& cls = "person") {
    Obj o;
    o.x = x - w / 2;
    o.y = y - h / 2;
    o.w = w;
    o.h = h;
    o.cls = cls;
    o.conf = conf;
    o.track = track;
    o.held = held;
    return o;
}

inline Obj head(int track, double x = 0.5, double y = 0.5) { return person(track, x, y, 0.05, 0.2, 0.9, false, "head"); }

using Frame = std::vector<Obj>;

inline std::vector<Event> run_frames(Rule& r, const std::vector<Frame>& frames, double fps = 10, long long start = T0) {
    std::vector<Event> ev;
    for (size_t i = 0; i < frames.size(); ++i) {
        auto e = r.process(start + static_cast<long long>(static_cast<double>(i) * 1000 / fps), frames[i]);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    return ev;
}

inline std::vector<Frame> rep(const Frame& f, size_t n) { return std::vector<Frame>(n, f); }

template <class R>
std::unique_ptr<R> mk(const json& config, json rid = 1, std::shared_ptr<RuleContext> ctx = nullptr) {
    const char* type = std::is_same<R, FaceRecognition>::value   ? "face_recognition"
                       : std::is_same<R, FaceAttendance>::value  ? "face_attendance"
                                                                 : "unauthorized_person";
    return std::make_unique<R>(json{{"id", rid}, {"camera_id", 3}, {"type", type}, {"config", config}}, ctx);
}

// any rule class: mkr<LineCross>("line_cross", {...}) == Python mk(LineCross, {...})
template <class R>
std::unique_ptr<R> mkr(const char* type, const json& config, json rid = 1, std::shared_ptr<RuleContext> ctx = nullptr) {
    return std::make_unique<R>(json{{"id", rid}, {"camera_id", 3}, {"type", type}, {"config", config}}, ctx);
}

// Obj(x=, y=, w=, h=, cls=, conf=, track=) (top-left corner, like the Python dataclass)
inline Obj obj_at(double x, double y, double w, double h, const std::string& cls, double conf, int track) {
    Obj o;
    o.x = x;
    o.y = y;
    o.w = w;
    o.h = h;
    o.cls = cls;
    o.conf = conf;
    o.track = track;
    return o;
}

// Attr(cam="3", track=, kind="plate", text=, conf=, cls=, area=) (cls "" = None). The default read (conf 0.9 of a
// 2000 px plate, a near vehicle) is sure enough to decide a valid plate at once (plate_recognition early_conf /
// early_area); tests that need an undecided vehicle read with a lower conf.
inline Attr plate_attr(int track, const std::string& text, std::optional<double> conf = 0.9,
                       const std::string& cls = "car", std::optional<long long> ts = std::nullopt, double area = 2000) {
    Attr a;
    a.cam = "3";
    a.track = track;
    a.kind = "plate";
    a.text = text;
    a.conf = conf;
    if (!cls.empty()) a.cls = cls;
    a.ts = ts;
    a.raw = json{{"t", "attr"}, {"cam", "3"}, {"track", track}, {"kind", "plate"}, {"text", text}, {"area", area}};
    if (conf) a.raw["conf"] = *conf;
    if (!cls.empty()) a.raw["cls"] = cls;
    return a;
}

inline Boxes boxes_msg(long long ts, const std::vector<Obj>& objs, const std::string& cam = "3", int w = 1920, int h = 1080) {
    Boxes b;
    b.cam = cam;
    b.ts = ts;
    b.w = w;
    b.h = h;
    b.objs = objs;
    return b;
}

inline std::vector<double> unit(int seed) { return std::vector<double>(UNIT_VECS[seed], UNIT_VECS[seed] + 8); }
inline std::vector<double> add(const std::vector<double>& a, const std::vector<double>& b, double k) {
    std::vector<double> o(a);
    for (size_t i = 0; i < o.size(); ++i) o[i] += k * b[i];
    return o;
}
inline json vec_json(const std::vector<double>& v) { return json(v); }

// test_rules.py _ctx(): A (staff, seed 1) and B (seeds 2, 3)
inline std::shared_ptr<RuleContext> ctx_rules() {
    auto c = std::make_shared<RuleContext>();
    c->employees.push_back({{"id", 11}, {"name", "Nguyễn Văn A"}, {"code", "NV01"}, {"embeddings", {unit(1)}}});
    c->employees.push_back({{"id", 12}, {"name", "Trần Thị B"}, {"code", "NV02"}, {"embeddings", {unit(2), unit(3)}}});
    return c;
}

// test_rules_v05.py _ctx(): staff A (Kho), staff B (Kế toán), VIP C, blacklist D
inline std::shared_ptr<RuleContext> ctx_v05() {
    auto c = std::make_shared<RuleContext>();
    c->employees.push_back({{"id", 11}, {"name", "Nguyễn Văn A"}, {"code", "NV01"}, {"department", "Kho"},
                            {"category", "staff"}, {"embeddings", {unit(1)}}});
    c->employees.push_back({{"id", 12}, {"name", "Trần Thị B"}, {"code", "NV02"}, {"department", "Kế toán"},
                            {"category", "staff"}, {"embeddings", {unit(2)}}});
    c->employees.push_back({{"id", 13}, {"name", "Khách C"}, {"code", "VIP1"}, {"department", nullptr},
                            {"category", "vip"}, {"embeddings", {unit(3)}}});
    c->employees.push_back({{"id", 14}, {"name", "Đối tượng D"}, {"code", "BL1"}, {"department", nullptr},
                            {"category", "blacklist"}, {"embeddings", {unit(4)}}});
    return c;
}

inline Attr face(int track, const std::vector<double>& vec, long long ts = T0, std::optional<double> q = 0.9,
                 const std::string& cls = "") {
    Attr a;
    a.cam = "3";
    a.track = track;
    a.kind = "face_emb";
    for (double v : vec) a.vec.push_back(static_cast<float>(v));
    a.q = q;
    a.ts = ts;
    if (!cls.empty()) a.cls = cls;
    return a;
}

inline std::vector<Event> vote(Rule& r, int track, const std::vector<double>& vec, int n = 3, long long ts = T0) {
    std::vector<Event> ev;
    for (int i = 0; i < n; ++i) {
        auto e = r.attr(face(track, vec, ts + i), ts + i);
        ev.insert(ev.end(), e.begin(), e.end());
    }
    return ev;
}

inline json square() { return json::array({{{"x", 0.2}, {"y", 0.2}}, {{"x", 0.8}, {"y", 0.2}}, {{"x", 0.8}, {"y", 0.8}}, {{"x", 0.2}, {"y", 0.8}}}); }
inline json full() { return json::array({{0, 0}, {1, 0}, {1, 1}, {0, 1}}); }

inline TrackKey P(int track) { return {"person", track}; }

// a fresh temporary directory (removed by the caller with rm_rf)
inline std::string tmpdir() {
    char tmpl[] = "/tmp/aibox-core-test-XXXXXX";
    char* d = mkdtemp(tmpl);
    REQUIRE(d != nullptr);
    return d;
}
inline void rm_rf(const std::string& d) {
    if (d.rfind("/tmp/aibox-core-test-", 0) == 0 && std::system(("rm -rf '" + d + "'").c_str()) != 0) MESSAGE("cannot remove " << d);
}

// EventPipeline send callback that sees the aiboxd POST /events body
template <class F>
EventPipeline::Send aiboxd_send(F f) {
    return [f](const OutgoingEvent& ev) mutable { f(aiboxd_event_body(ev)); };
}

}  // namespace t
