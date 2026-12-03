// C3 plate flow (2026-10-23 spec): a vehicle inside the rule polygon (whole frame without one) is read
// (crop_only -> plate_det -> plate_ocr) until its plate is decided; a decided vehicle - every track linked to it - is
// never read again; one event per vehicle (track links, per-plate dedupe while the vehicle is in view).
#include "helpers.hpp"

#include "core.hpp"

using namespace t;

namespace {

using CropOnly = std::map<std::string, std::optional<std::vector<int>>>;

Obj veh(int track, double x, double y, const std::string& cls = "car", double conf = 0.9) {
    double w = cls == "motorbike" ? 0.04 : 0.2, h = cls == "motorbike" ? 0.08 : 0.15;
    return person(track, x, y, w, h, conf, false, cls);
}

struct Flow {
    std::shared_ptr<PlateRecognition> rule;
    CameraRules cr;
    std::vector<Event> events;
    explicit Flow(const json& cfg)
        : rule(mkr<PlateRecognition>("plate_recognition", cfg, 1, std::make_shared<RuleContext>())), cr("3", {rule}) {}
    void frame(long long ts, const std::vector<Obj>& objs) {
        auto e = cr.on_boxes(boxes_msg(ts, objs));
        events.insert(events.end(), e.begin(), e.end());
    }
    void read(long long ts, int track, const std::string& text, const std::string& cls = "car", double conf = 0.9,
              double area = 2000) {
        auto e = cr.on_attr(plate_attr(track, text, conf, cls, ts, area));
        events.insert(events.end(), e.begin(), e.end());
        // as Core::sync_shots after every attr: the shots wanted are requested only now
        for (const auto& [r, key] : cr.take_shots().first)
            r->set_shot(key, "shot-" + std::to_string(++shots), ts, json(), std::nullopt);
    }
    int shots = 0;
    CropOnly crops(const std::vector<Obj>& objs) { return cr.crop_only(objs).value_or(CropOnly{}); }
};

json all() { return {{"alert_on", "all"}}; }

}  // namespace

TEST_CASE("plate flow: only vehicles inside the polygon are read, low-score boxes never") {
    json cfg = all();
    cfg["polygon"] = square();
    Flow f(cfg);
    std::vector<Obj> objs = {veh(1, 0.5, 0.5), veh(2, 0.9, 0.5), veh(3, 0.1, 0.5, "motorbike"),
                             veh(4, 0.4, 0.4, "car", 0.2), veh(5, 0.6, 0.6, "motorbike")};
    f.frame(T0, objs);
    CHECK(f.crops(objs) == CropOnly{{"car", std::vector<int>{1}}, {"motorbike", std::vector<int>{5}}});
    // car 2 drives into the zone: read from then on
    objs[1] = veh(2, 0.7, 0.5);
    f.frame(T0 + 100, objs);
    CHECK(f.crops(objs)["car"] == std::optional<std::vector<int>>(std::vector<int>{1, 2}));
}

TEST_CASE("plate flow: no reads after the decision, for every track linked to the vehicle (no polygon)") {
    Flow f(all());
    std::vector<Obj> objs = {veh(7, 0.5, 0.5), veh(3, 0.505, 0.5, "motorbike")};
    objs[1].w = 0.2;  // the same vehicle seen as a motorbike too (IoU >= link_iou): one vehicle
    objs[1].h = 0.15;
    objs[1].x = 0.505 - 0.1;
    objs[1].y = 0.5 - 0.075;
    f.frame(T0, objs);
    CHECK(f.rule->root({"motorbike", 3}) == f.rule->root({"car", 7}));
    CHECK(f.crops(objs) == CropOnly{{"car", std::vector<int>{7}}, {"motorbike", std::vector<int>{3}}});
    f.read(T0 + 50, 7, "30A12345");
    f.read(T0 + 60, 3, "30A12345", "motorbike");  // the vehicle was decided on the first (sure) read: ignored
    f.frame(T0 + 100, objs);
    CHECK(f.events.size() == 1);  // with the next frame: the shot of the deciding read is in by then
    CHECK(f.crops(objs) == CropOnly{{"car", std::vector<int>{}}, {"motorbike", std::vector<int>{}}});
    // a motorbike track appearing on the decided car (IoU link) is part of it: not read either
    std::vector<Obj> more = objs;
    more.push_back(objs[1]);
    more.back().track = 11;
    f.frame(T0 + 200, more);
    CHECK(f.crops(more) == CropOnly{{"car", std::vector<int>{}}, {"motorbike", std::vector<int>{}}});
    CHECK(f.events.size() == 1);
}

TEST_CASE("plate flow: one event per vehicle across a class flip and a lost / re-found motorbike") {
    Flow f(all());
    // a car with a second (motorbike) track on it for a moment, reads split between the two tracks
    for (int i = 0; i < 10; ++i) {
        std::vector<Obj> objs = {veh(1, 0.3, 0.3 + 0.01 * i)};
        if (i >= 3 && i <= 6) {
            Obj dup = objs[0];
            dup.cls = "motorbike";
            dup.track = 2;
            objs.push_back(dup);
        }
        f.frame(T0 + 100 * i, objs);
        if (i == 4) f.read(T0 + 100 * i + 10, 2, "30A12345", "motorbike");
        if (i == 5) f.read(T0 + 100 * i + 10, 1, "30A12345");
        if (i >= 6) f.read(T0 + 100 * i + 10, 1, "30A12345");  // more reads of a decided vehicle: nothing
    }
    REQUIRE(f.events.size() == 1);
    CHECK(f.events[0].extra["plate"] == "30A12345");
    // a motorbike lost by the tracker for 0.2 s and re-found under a new id right there: the same vehicle
    long long t = T0 + 5000;
    for (int i = 0; i < 5; ++i) f.frame(t + 100 * i, {veh(5, 0.7 + 0.005 * i, 0.5, "motorbike")});
    f.read(t + 210, 5, "59X112345", "motorbike", 0.6);  // unsure: still undecided when the track is lost
    f.frame(t + 500, {});
    f.frame(t + 600, {});
    for (int i = 7; i < 20; ++i) {
        f.frame(t + 100 * i, {veh(6, 0.7 + 0.005 * (i - 4), 0.5, "motorbike")});
        if (i == 8) {
            CHECK(f.rule->root({"motorbike", 6}) == f.rule->root({"motorbike", 5}));
            f.read(t + 100 * i + 10, 6, "59X112345", "motorbike");
        }
    }
    REQUIRE(f.events.size() == 2);
    CHECK(f.events[1].extra["plate"] == "59X112345");
    // re-found again after the decision (a decided vehicle takes no new track): read again as a new vehicle, the
    // same plate is deduped - still one event
    f.frame(t + 2000, {});
    f.frame(t + 2100, {});
    for (int i = 0; i < 5; ++i) {
        std::vector<Obj> objs = {veh(9, 0.78, 0.5, "motorbike")};
        f.frame(t + 2200 + 100 * i, objs);
        if (i == 0) CHECK(f.crops(objs)["motorbike"] == std::optional<std::vector<int>>(std::vector<int>{9}));
        if (i < 2) f.read(t + 2200 + 100 * i + 10, 9, "59X112345", "motorbike");
        if (i == 4) CHECK(f.crops(objs)["motorbike"] == std::optional<std::vector<int>>(std::vector<int>{}));
    }
    CHECK(f.events.size() == 2);
}

TEST_CASE("plate flow: the same plate within the dedupe window, counted from when the vehicle was last seen") {
    Flow f(all());
    // car 1 in view 60 s (a queue), read at once: one event
    for (int s = 0; s <= 60; ++s) {
        f.frame(T0 + 1000LL * s, {veh(1, 0.5, 0.5)});
        if (s < 2) f.read(T0 + 1000LL * s + 10, 1, "51G99999");
    }
    REQUIRE(f.events.size() == 1);
    // the tracker loses it for 2 s (> link_s: a new vehicle) and re-reads the plate: 2 s after it was last seen,
    // not 62 s after its event (Python: a second event)
    for (int s = 62; s <= 70; ++s) {
        f.frame(T0 + 1000LL * s, {veh(2, 0.5, 0.5)});
        if (s < 64) f.read(T0 + 1000LL * s + 10, 2, "51G99999");
    }
    CHECK(f.events.size() == 1);
    // gone; the same plate 30 s later is a new visit: an event
    for (int s = 71; s < 100; ++s) f.frame(T0 + 1000LL * s, {});
    for (int s = 100; s < 103; ++s) {
        f.frame(T0 + 1000LL * s, {veh(3, 0.5, 0.5)});
        f.read(T0 + 1000LL * s + 10, 3, "51G99999");
    }
    CHECK(f.events.size() == 2);
    // two different vehicles with different plates at the same time: two events
    f.frame(T0 + 110000, {veh(4, 0.2, 0.5), veh(5, 0.8, 0.5)});
    for (int i = 0; i < 2; ++i) {
        f.read(T0 + 110010 + i, 4, "29C11111");
        f.read(T0 + 110020 + i, 5, "30E22222");
    }
    f.frame(T0 + 110100, {veh(4, 0.2, 0.5), veh(5, 0.8, 0.5)});
    CHECK(f.events.size() == 4);
}

TEST_CASE("plate flow: a vehicle parked in view longer than the track cooldown fires once") {
    Flow f(all());
    for (int s = 0; s < 400; ++s) {
        f.frame(T0 + 1000LL * s, {veh(1, 0.5, 0.5)});
        if (s < 2) f.read(T0 + 1000LL * s + 10, 1, "30A12345");
        if (s > 350) f.read(T0 + 1000LL * s + 20, 1, "30A12345");  // an engine still reading (no crop_only yet)
    }
    CHECK(f.events.size() == 1);  // Python: the track cooldown (300 s) expires and the car fires again
}

TEST_CASE("plate flow: zone camera - read interval 0.15 s, crop_only reaches the engine") {
    json cfg = all();
    cfg["polygon"] = square();
    CHECK(plate_interval({{{"type", "plate_recognition"}, {"config", cfg}}}) == std::optional<double>(0.15));
    CHECK(!plate_interval({{{"type", "plate_recognition"}, {"config", all()}}}));  // whole frame: engine default
}

// ------------------------------------------------------------------ decision policy C (2026-10-26): the best read
TEST_CASE("plate policy C: a sure, valid read of a near plate decides at once") {
    Flow f(all());
    f.frame(T0, {veh(1, 0.3, 0.5), veh(2, 0.7, 0.5)});
    f.read(T0 + 10, 1, "30A12345", "car", 0.71);  // just under early_conf: the best read so far, not decided
    CHECK(f.events.empty());
    CHECK(f.rule->labels.at({"car", 1}) == "30A-123.45 ?");
    f.read(T0 + 400, 1, "30A12345", "car", PlateRecognition::default_early_conf);  // > shot_gap_ms: a new shot
    CHECK(f.rule->decided.contains({"car", 1}));
    CHECK(f.rule->labels.at({"car", 1}) == "30A-123.45");
    // the event waits for the next frame: the shot of the deciding read is requested after on_attr returns, and the
    // event image is that shot (regression 2026-10-26: early events went out without an image)
    CHECK(f.events.empty());
    f.frame(T0 + 450, {veh(1, 0.3, 0.5), veh(2, 0.7, 0.5)});
    REQUIRE(f.events.size() == 1);
    CHECK(f.events[0].extra["plate"] == "30A12345");
    CHECK(f.events[0].extra["reads"] == 2);
    CHECK(f.events[0].shot == "shot-" + std::to_string(f.shots));
    // however sure, a plate under early_area px (a far vehicle) or not a Vietnamese layout is not decided on
    f.read(T0 + 500, 2, "51G99999", "car", 0.95, PlateRecognition::default_car_early.early_area - 1);
    f.read(T0 + 510, 2, "51G9999X", "car", 0.95);
    CHECK(f.rule->best_read.contains({"car", 2}));
    CHECK(!f.rule->decided.contains({"car", 2}));
    CHECK(f.events.size() == 1);
    // early_conf / early_area come from the rule config
    json cfg = all();
    cfg["early_area"] = 500;
    Flow g(cfg);
    g.frame(T0, {veh(2, 0.7, 0.5)});
    g.read(T0 + 30, 2, "51G99999", "car", 0.95, 600);
    CHECK(g.rule->decided.contains({"car", 2}));
    // a vehicle decided by its last read and gone before another frame still fires, with that read's shot
    auto gone = g.rule->on_track_gone({"car", 2}, T0 + 40);
    REQUIRE(gone.size() == 1);
    CHECK(gone[0].shot == "shot-1");
}

TEST_CASE("plate policy C: a decided text that is not a Vietnamese layout keeps the unsure label") {
    Flow f(all());
    f.frame(T0, {veh(1, 0.4, 0.5, "motorbike")});
    f.read(T0 + 10, 1, "1C980", "motorbike", 0.9);  // OCR noise: never shown before the decision
    CHECK(!f.rule->labels.count({"motorbike", 1}));
    f.frame(T0 + 600, {veh(1, 0.4, 0.5, "motorbike")});  // decide_after_s: only on a Vietnamese layout read
    CHECK(f.events.empty());
    CHECK(!f.rule->decided.contains({"motorbike", 1}));
    f.frame(T0 + 2000, {});  // lost (lost_s): decided on its best read
    REQUIRE(f.events.size() == 1);
    CHECK(f.events[0].extra["valid"] == false);
    CHECK(f.events[0].extra["certain"] == false);
    CHECK(f.rule->labels.at({"motorbike", 1}) == f.events[0].extra["plate_display"].get<std::string>() + " ?");
}

TEST_CASE("plate policy C: a motorbike is decided after decide_after_s in the zone, a car waits") {
    json cfg = all();
    cfg["polygon"] = square();
    Flow f(cfg);
    f.frame(T0, {veh(1, 0.4, 0.5, "motorbike"), veh(2, 0.6, 0.5)});
    f.read(T0 + 10, 1, "29C11111", "motorbike", 0.6);  // unsure: no early decision
    f.read(T0 + 20, 2, "30A12345", "car", 0.6);
    f.frame(T0 + 400, {veh(1, 0.4, 0.5, "motorbike"), veh(2, 0.6, 0.5)});
    CHECK(f.events.empty());
    f.frame(T0 + 500, {veh(1, 0.4, 0.5, "motorbike"), veh(2, 0.6, 0.5)});  // 0.5 s in the zone
    REQUIRE(f.events.size() == 1);
    CHECK(f.events[0].extra["plate"] == "29C11111");
    CHECK(f.events[0].shot == "shot-1");  // its best read's shot
    CHECK(f.rule->labels.at({"motorbike", 1}) == "29C-111.11");
    CHECK(!f.rule->decided.contains({"car", 2}));  // cars: decided on leaving the zone
    // the time limit comes from the rule config ("decide_after_s" for cars)
    cfg["decide_after_s"] = 0.3;
    Flow g(cfg);
    g.frame(T0, {veh(2, 0.6, 0.5)});
    g.read(T0 + 20, 2, "30A12345", "car", 0.6);
    g.frame(T0 + 350, {veh(2, 0.6, 0.5)});
    CHECK(g.events.size() == 1);
}

TEST_CASE("plate vote: an undecided vehicle leaving the zone gets the text with the most read score") {
    // 2026-11-20: the vote replaced policy C's single best read (one sharper wrong read beat a plate read right
    // several times); a text that is not a Vietnamese layout still never wins over one that is
    json cfg = all();
    cfg["polygon"] = square();
    Flow f(cfg);
    f.frame(T0, {veh(1, 0.5, 0.4)});
    f.read(T0 + 10, 1, "30A12845", "car", 0.65);
    f.read(T0 + 20, 1, "30A12345", "car", 0.70);  // the best single read
    f.read(T0 + 30, 1, "30A12845", "car", 0.65);  // read twice: 2 x 0.65 > 0.70
    f.read(T0 + 40, 1, "3OA12345", "car", 0.71);  // surer, but not a Vietnamese layout
    CHECK(f.rule->labels.at({"car", 1}) == "30A-128.45 ?");
    for (int i = 1; i <= 6; ++i) f.frame(T0 + 100 * i, {veh(1, 0.5, 0.4 + 0.1 * i)});  // out of the zone at y > 0.8
    REQUIRE(f.events.size() == 1);
    CHECK(f.events[0].extra["plate"] == "30A12845");
    CHECK(f.events[0].extra["votes"] == 2);
    CHECK(f.events[0].extra["reads"] == 4);
    CHECK(f.events[0].ts <= T0 + 600);  // exit_frames after leaving, not when the track ends
}

TEST_CASE("plate policy C: linked tracks keep the better of their best reads") {
    for (bool better_on_newer : {false, true}) {
        Flow f(all());
        Obj car = veh(1, 0.3, 0.5), bike = veh(2, 0.7, 0.5, "motorbike");
        bike.w = car.w;
        bike.h = car.h;
        bike.y = car.y;
        f.frame(T0, {car});
        bike.x = 0.6;
        f.frame(T0 + 100, {car, bike});  // two vehicles so far
        f.read(T0 + 110, 1, better_on_newer ? "30A12845" : "30A12345", "car", better_on_newer ? 0.6 : 0.7);
        f.read(T0 + 120, 2, better_on_newer ? "30A12345" : "30A12845", "motorbike", better_on_newer ? 0.7 : 0.6);
        bike.x = car.x;  // the motorbike box is the car: one vehicle (class flip)
        f.frame(T0 + 200, {car, bike});
        REQUIRE(f.rule->root({"motorbike", 2}) == f.rule->root({"car", 1}));
        CHECK(f.rule->labels.at({"car", 1}) == "30A-123.45 ?");
        CHECK(f.rule->labels.at({"motorbike", 2}) == "30A-123.45 ?");
        for (int i = 3; i < 16; ++i) f.frame(T0 + 100 * i, {});  // lost: decided
        REQUIRE(f.events.size() == 1);
        CHECK(f.events[0].extra["plate"] == "30A12345");
        CHECK(f.events[0].extra["reads"] == 2);
    }
}

TEST_CASE("plate policy C: certain = a Vietnamese layout read with conf >= certain_conf") {
    auto decide_on = [](const json& cfg, const std::string& text, double conf) {
        Flow f(cfg);
        f.frame(T0, {veh(1, 0.5, 0.5)});
        f.read(T0 + 10, 1, text, "car", conf);
        for (int i = 1; i < 15; ++i) f.frame(T0 + 100 * i, {});  // lost: decided
        REQUIRE(f.events.size() == 1);
        return f.events[0];
    };
    Event sure = decide_on(all(), "30A12345", PlateRecognition::default_certain_conf);
    CHECK(sure.extra["certain"] == true);
    CHECK(sure.extra["valid"] == true);
    CHECK(sure.extra["read_conf"] == PlateRecognition::default_certain_conf);
    CHECK(!sure.extra.contains("agreement"));
    CHECK(sure.title == "Biển số: 30A-123.45");
    Event unsure = decide_on(all(), "30A12345", 0.65);
    CHECK(unsure.extra["certain"] == false);
    CHECK(unsure.title == "Biển số (chưa chắc chắn): 30A-123.45");
    CHECK(decide_on(all(), "30A1234567", 0.95).extra["certain"] == false);  // not a Vietnamese layout
    json cfg = all();
    cfg["certain_conf"] = 0.6;
    CHECK(decide_on(cfg, "30A12345", 0.65).extra["certain"] == true);
}

TEST_CASE("plate policy C: vehicle_access logs a pass with the best read, a sure read at once") {
    auto r = mkr<VehicleAccess>("vehicle_access", {{"line", {{0, 0.5}, {1, 0.5}}}});
    auto walk = [](int track) {
        std::vector<Frame> out;
        for (int i = 0; i < 10; ++i) out.push_back({veh(track, 0.5, 0.3 + 0.4 * i / 9)});
        return out;
    };
    auto ev = run_frames(*r, walk(1));  // crosses: waits for the plate
    CHECK(ev.empty());
    r->attr(plate_attr(1, "30A12845", 0.6), T0 + 1000);
    r->attr(plate_attr(1, "30A12345", 0.68), T0 + 1050);
    ev = run_frames(*r, rep(Frame{}, 15), 10, T0 + 1100);  // lost: the pass is logged with the best read
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["event"] == "in");
    CHECK(ev[0].extra["plate"] == "30A12345");
    ev = run_frames(*r, walk(2), 10, T0 + 5000);
    CHECK(ev.empty());
    ev = r->attr(plate_attr(2, "51G99999"), T0 + 6000);  // sure: logged at once
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "51G99999");
}
