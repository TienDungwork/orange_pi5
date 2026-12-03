// The aioc vehicle functions through the rule framework (CameraRules): plate events, IN/OUT, NO_HELMET attached to
// the plate event, WRONG_WAY without a plate (parked path), UNKOWN, catalog / requirements, legacy default.
#include <doctest.h>

#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "rules/camera_rules.hpp"
#include "rules/plates.hpp"
#include "rules/registry.hpp"
#include "rules/vehicle_aioc.hpp"

using namespace aibox;

namespace {

constexpr long long T0 = 1760000000000LL;

std::shared_ptr<Rule> mk(const std::string& cam, int id, const std::string& type, json cfg) {
    auto r = build_rule(json{{"id", id}, {"camera_id", cam}, {"type", type}, {"config", cfg}}, nullptr);
    REQUIRE(r);
    return std::shared_ptr<Rule>(std::move(r));
}

json zone(double y0, double y1) {
    return json::array({{{"x", 0.0}, {"y", y0}}, {{"x", 1.0}, {"y", y0}}, {{"x", 1.0}, {"y", y1}}, {{"x", 0.0}, {"y", y1}}});
}

json hline(double y) { return json::array({{{"x", 0.0}, {"y", y}}, {{"x", 1.0}, {"y", y}}}); }

Obj veh(int track, const std::string& cls, double cx, double top, double w = 0.1, double h = 0.15) {
    Obj o;
    o.x = cx - w / 2;
    o.y = top;
    o.w = w;
    o.h = h;
    o.cls = cls;
    o.conf = 0.9;
    o.track = track;
    return o;
}

Boxes frame(const std::string& cam, long long ts, std::vector<Obj> objs) {
    Boxes b;
    b.cam = cam;
    b.ts = ts;
    b.w = 1920;
    b.h = 1080;
    b.objs = std::move(objs);
    return b;
}

Attr plate_read(const std::string& cam, int track, const std::string& text, long long ts) {
    Attr a;
    a.cam = cam;
    a.track = track;
    a.kind = "plate";
    a.text = text;
    a.conf = 0.8;
    a.cls = "car";
    a.ts = ts;
    a.jpg = std::string("JPEGDATA");
    json chars = json::array();
    for (char c : text) chars.push_back({{"c", std::string(1, c)}, {"conf", 0.9}});
    a.raw = {{"t", "attr"}, {"kind", "plate"}, {"track", track}, {"text", text}, {"char_conf", 0.9}, {"area", 1500},
             {"chars", chars}, {"plate_color", "WHITE"}};
    return a;
}

// what Core::sync_shots does after every message: snap each wanted shot ("shot-<n>", taken at frame ts) and
// release the discarded ones
struct Shots {
    int n = 0;
    std::map<std::string, long long> taken;  // req -> frame ts it was taken at
    std::set<std::string> discarded;
    void sync(CameraRules& cr, long long ts) {
        auto [want, drop] = cr.take_shots();
        for (const auto& d : drop) discarded.insert(d);
        for (const auto& [rule, key] : want) {
            const std::string req = "shot-" + std::to_string(++n);
            taken[req] = ts;
            rule->set_shot(key, req, ts, json(), std::nullopt);
        }
    }
};

std::vector<Event> run(CameraRules& cr, const std::string& cam, long long t0, int n, double fps,
                       const std::function<std::vector<Obj>(int)>& objs,
                       const std::function<std::vector<Attr>(int, long long)>& attrs = nullptr, Shots* shots = nullptr) {
    std::vector<Event> out;
    for (int i = 0; i < n; ++i) {
        const long long ts = t0 + static_cast<long long>(i * 1000.0 / fps);
        auto e = cr.on_boxes(frame(cam, ts, objs(i)));
        out.insert(out.end(), e.begin(), e.end());
        if (shots) shots->sync(cr, ts);
        if (attrs)
            for (const Attr& a : attrs(i, ts)) {
                auto e2 = cr.on_attr(a);
                out.insert(out.end(), e2.begin(), e2.end());
                if (shots) shots->sync(cr, ts);
            }
    }
    return out;
}

}  // namespace

TEST_CASE("aioc catalog: requirements, legacy default") {
    const json nh = {{"type", "no_helmet"}, {"config", json::object()}};
    CHECK(rule_requires(nh) == std::vector<std::string>{"detect:motorbike", "helmet:detect"});
    auto opt = rule_optional(nh);
    CHECK(std::find(opt.begin(), opt.end(), "bike:filter") != opt.end());
    CHECK(rule_requires({{"type", "wrong_way"}, {"config", json::object()}}) ==
          std::vector<std::string>{"detect:car", "detect:motorbike"});
    auto legacy = mk("cat", 1, "plate_recognition", json::object());
    CHECK(dynamic_cast<PlateRecognition*>(legacy.get()) != nullptr);
    auto aioc = mk("cat", 2, "plate_recognition", {{"logic", "aioc"}});
    CHECK(dynamic_cast<AiocPlate*>(aioc.get()) != nullptr);
    CHECK(aioc->classes == std::set<std::string>{"car", "motorbike", "bus", "truck"});
}

TEST_CASE("aioc plate event: vote, finalize after leaving the zone, direction IN, crop, colour") {
    const std::string cam = "aioc1";
    auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}});
    auto dir = mk(cam, 2, "direction_line", {{"line", hline(0.5)}, {"label", "IN"}, {"direction", "a_to_b"}});
    CameraRules cr(cam, {plate, dir});
    // a car drives down from top 0.05 to 0.85 in 4 s (20 fps), then stays out of the zone
    auto objs = [](int i) {
        const double top = std::min(0.80, 0.05 + 0.01 * i);
        return std::vector<Obj>{veh(5, "car", 0.5, top)};
    };
    int reads = 0;
    std::vector<std::string> texts = {"30A12345", "30A12345", "30A12346"};
    auto attrs = [&](int, long long ts) {
        std::vector<Attr> out;
        auto keys = plate->plate_tracks({veh(5, "car", 0.5, 0.4)});
        if (keys && !keys->empty() && reads < 3) out.push_back(plate_read(cam, 5, texts[size_t(reads++)], ts));
        return out;
    };
    auto ev = run(cr, cam, T0, 140, 20, objs, attrs);
    CHECK(reads == 3);
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.rule_type == "plate_recognition");
    CHECK(e.extra["plate"] == "30A12345");
    CHECK(e.extra["status"] == "DETECTED");
    CHECK(e.extra["plate_color"] == "WHITE");
    CHECK(e.extra["direction"] == "IN");
    CHECK(e.extra["vehicle_type"] == "CAR");
    CHECK(e.extra["logic"] == "aioc");
    CHECK(e.extra["reads"] == 3);
    CHECK(e.plate_jpg.value_or("") == "JPEGDATA");
    CHECK(e.own_attrs);
    CHECK(e.title == "Biển số: 30A-123.45");
    // decided: no more reads, LiveView label
    auto keys = plate->plate_tracks({veh(5, "car", 0.5, 0.4)});
    CHECK((keys && keys->empty()));
    CHECK(plate->labels[TrackKey{"car", 5}] == "30A-123.45");
}

TEST_CASE("aioc UNKOWN for a vehicle that crossed the zone unread (send_mode 2); none with send_mode 1") {
    for (int mode : {2, 1}) {
        const std::string cam = "aioc2-" + std::to_string(mode);
        auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}, {"send_mode", mode}});
        CameraRules cr(cam, {plate});
        auto ev = run(cr, cam, T0, 140, 20, [](int i) {
            return std::vector<Obj>{veh(9, "motorbike", 0.5, std::min(0.80, 0.05 + 0.01 * i), 0.05, 0.12)};
        });
        if (mode == 2) {
            REQUIRE(ev.size() == 1);
            CHECK(ev[0].extra["plate"] == "UNKOWN");
            CHECK(ev[0].extra["vehicle_type"] == "MOTORBIKE");
            CHECK(ev[0].extra["total_number_of_seats"] == 2);
            CHECK(ev[0].extra["manufacturer"].is_null());
        } else {
            CHECK(ev.empty());
        }
    }
}

TEST_CASE("aioc NO_HELMET goes out with the plate event (one message per code, no plain plate event)") {
    const std::string cam = "aioc3";
    auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}});
    auto nh = mk(cam, 2, "no_helmet", json::object());
    auto ov = mk(cam, 3, "overload_passenger", json::object());
    CameraRules cr(cam, {plate, nh, ov});
    // a motorbike in the zone for 2 s, then below it
    auto objs = [](int i) {
        const double top = i < 40 ? 0.40 : 0.85;
        return std::vector<Obj>{veh(7, "motorbike", 0.5, top, 0.1, 0.13)};
    };
    auto attrs = [&](int i, long long ts) {
        std::vector<Attr> out;
        if (i >= 10 && i < 14) {  // 4 samples: one rider without a helmet
            Attr a;
            a.cam = cam;
            a.track = 7;
            a.kind = "helmet";
            a.cls = "motorbike";
            a.ts = ts;
            a.raw = {{"kind", "helmet"},
                     {"track", 7},
                     {"n", i - 9},
                     {"vbox", {0.45, 0.40, 0.55, 0.53}},
                     {"bike", "good"},
                     {"heads", json::array({{{"cls", "no_helmet"}, {"conf", 0.95}, {"box", {0.49, 0.42, 0.51, 0.455}}}})},
                     {"others", json::array()}};
            out.push_back(a);
        }
        if (i == 15) {
            Attr w;
            w.cam = cam;
            w.track = 7;
            w.kind = "helmet_window";
            w.ts = ts;
            w.raw = {{"kind", "helmet_window"}, {"closed", true}};
            out.push_back(w);
        }
        if (i == 20 || i == 22) {
            Attr p = plate_read(cam, 7, "59A12345", ts);
            p.cls = "motorbike";
            out.push_back(p);
        }
        return out;
    };
    auto ev = run(cr, cam, T0, 100, 20, objs, attrs);
    REQUIRE(ev.size() == 1);
    const Event& e = ev[0];
    CHECK(e.rule_type == "no_helmet");
    CHECK(e.extra["violation_type_code"] == "NO_HELMET");
    CHECK(e.extra["violation_evidence"]["helmet_detected"] == false);
    CHECK(e.extra["violation_evidence"]["rider_count"] == 1);
    CHECK(e.extra["plate"] == "59A12345");
    CHECK(e.extra["vehicle_type"] == "MOTORBIKE");
    CHECK(e.extra["total_number_of_seats"] == 2);
    CHECK(e.title == "Không đội mũ bảo hiểm · 59A-123.45");
}

TEST_CASE("aioc WRONG_WAY without a plate rule: parked, sent at once with send_mode 2") {
    const std::string cam = "aioc4";
    // forbidden direction: downwards across y = 0.5
    auto ww = mk(cam, 1, "wrong_way", {{"line", hline(0.5)}, {"direction", "a_to_b"}});
    CameraRules cr(cam, {ww});
    auto down = run(cr, cam, T0, 90, 20, [](int i) {
        return std::vector<Obj>{veh(3, "car", 0.5, 0.1 + 0.006 * i)};  // bottom 0.25 -> 0.78
    });
    REQUIRE(down.size() == 1);
    CHECK(down[0].rule_type == "wrong_way");
    CHECK(down[0].extra["violation_type_code"] == "WRONG_WAY");
    CHECK(down[0].extra["status"] == "NOT_DETECTED");
    CHECK(down[0].extra["plate"].is_null());
    CHECK(down[0].extra["vehicle_type"] == "CAR");
    CHECK(ww->violating.count(TrackKey{"car", 3}) == 1);  // red on the LiveView while the track carries the code
    // the legal direction (upwards) never fires
    auto up = run(cr, cam, T0 + 60000, 90, 20, [](int i) {
        return std::vector<Obj>{veh(4, "car", 0.5, 0.65 - 0.006 * i)};
    });
    CHECK(up.empty());
}

TEST_CASE("aioc a truck is read and reported (quirk 1); dcls votes the class") {
    const std::string cam = "aioc5";
    auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}});
    CameraRules cr(cam, {plate});
    int reads = 0;
    auto ev = run(
        cr, cam, T0, 140, 20,
        [](int i) {
            Obj o = veh(11, "car", 0.5, std::min(0.80, 0.05 + 0.01 * i), 0.2, 0.2);
            o.dcls = "truck";  // the track was first reported as a car; its detections say truck
            return std::vector<Obj>{o};
        },
        [&](int i, long long ts) {
            std::vector<Attr> out;
            if (i >= 30 && reads < 2) {
                ++reads;
                out.push_back(plate_read(cam, 11, "29C12345", ts));
            }
            return out;
        });
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["vehicle_type"] == "TRUCK");
    CHECK(ev[0].extra["total_number_of_seats"] == 2);
    CHECK(ev[0].extra["plate"] == "29C12345");
}

TEST_CASE("aioc event frames: the read text's best frame, presence frame for UNKOWN, decision frame for WRONG_WAY") {
    {  // plate: the frame of the final text's best read (largest vehicle), not a frame snapped at the event
        const std::string cam = "aioc6";
        auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}});
        CameraRules cr(cam, {plate});
        Shots shots;
        int reads = 0;
        std::vector<long long> read_ts;
        auto ev = run(
            cr, cam, T0, 140, 20,
            [](int i) { return std::vector<Obj>{veh(5, "car", 0.5, std::min(0.80, 0.05 + 0.01 * i))}; },
            [&](int i, long long ts) {
                std::vector<Attr> out;
                if (i >= 15 && i % 6 == 0 && reads < 4) {  // the car grows: every read is a better sample
                    Attr a = plate_read(cam, 5, reads == 1 ? "30A12346" : "30A12345", ts);
                    a.raw["vbox"] = {0.45, 0.05 + 0.01 * i, 0.55, 0.2 + 0.01 * i + 0.002 * reads};
                    out.push_back(a);
                    read_ts.push_back(ts);
                    ++reads;
                }
                return out;
            },
            &shots);
        REQUIRE(ev.size() == 1);
        REQUIRE(ev[0].shot);
        CHECK(shots.taken.at(*ev[0].shot) == read_ts.back());  // the last (nearest) read of 30A12345
        CHECK(!shots.discarded.count(*ev[0].shot));
    }
    {  // UNKOWN: a presence frame while it crossed the zone
        const std::string cam = "aioc7";
        auto plate = mk(cam, 1, "plate_recognition", {{"logic", "aioc"}, {"polygon", zone(0.3, 0.7)}});
        CameraRules cr(cam, {plate});
        Shots shots;
        auto ev = run(
            cr, cam, T0, 140, 20,
            [](int i) { return std::vector<Obj>{veh(9, "motorbike", 0.5, std::min(0.80, 0.05 + 0.01 * i), 0.05, 0.12)}; },
            nullptr, &shots);
        REQUIRE(ev.size() == 1);
        CHECK(ev[0].extra["plate"] == "UNKOWN");
        REQUIRE(ev[0].shot);
        const long long at = shots.taken.at(*ev[0].shot);
        CHECK((at > T0 + 600 && at < T0 + 2800));  // inside the zone (entered ~0.7 s, left ~2.7 s)
        CHECK(shots.n <= 3);
    }
    {  // WRONG_WAY: the frame of the decision (just after the crossing)
        const std::string cam = "aioc8";
        auto ww = mk(cam, 1, "wrong_way", {{"line", hline(0.5)}, {"direction", "a_to_b"}});
        CameraRules cr(cam, {ww});
        Shots shots;
        auto ev = run(cr, cam, T0, 90, 20, [](int i) { return std::vector<Obj>{veh(3, "car", 0.5, 0.1 + 0.006 * i)}; },
                      nullptr, &shots);
        REQUIRE(ev.size() == 1);
        REQUIRE(ev[0].shot);
        CHECK(std::llabs(shots.taken.at(*ev[0].shot) - ev[0].ts) <= 100);
    }
}

TEST_CASE("aioc plate read interval: 0.25 s by default, config read_interval_s") {
    const RuleTypeInfo& info = *rule_type("plate_recognition");
    CHECK(plate_interval_for(info, {{"logic", "aioc"}}) == doctest::Approx(0.25));
    CHECK(plate_interval_for(info, {{"logic", "aioc"}, {"read_interval_s", 0.3}}) == doctest::Approx(0.3));
    CHECK(plate_interval_for(info, {{"logic", "aioc"}, {"read_interval_s", 0.01}}) == doctest::Approx(0.1));
    CHECK(plate_interval_for(info, {{"polygon", zone(0.3, 0.7)}}) == doctest::Approx(0.15));  // legacy unchanged
}
