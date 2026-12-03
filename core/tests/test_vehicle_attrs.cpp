// Vehicle attributes (brand / colour / seats of a car, engine attr kind "vehicle_attr", model car_attribute_v1, about
// once per car track): the per-camera store (best conf, the tracks of one vehicle, GC), the display names, the merge
// into the events of every function on vehicles, the LiveView "attrs" and the optional capability (2026-10-28).
#include "helpers.hpp"

#include "capabilities.hpp"
#include "liveview.hpp"

using namespace t;

namespace {

Attr va_attr(int track, const std::string& brand, const std::string& color, const std::string& seat, double conf,
             const std::string& cls = "car", std::optional<long long> ts = std::nullopt) {
    Attr a;
    a.cam = "3";
    a.track = track;
    a.kind = "vehicle_attr";
    a.conf = conf;
    a.ts = ts;
    if (!cls.empty()) a.cls = cls;
    a.raw = json{{"t", "attr"},       {"cam", "3"},          {"track", track},       {"kind", "vehicle_attr"},
                 {"model", "car_attribute_v1"}, {"brand", brand}, {"brand_conf", conf}, {"color", color},
                 {"color_conf", conf}, {"seat", seat},        {"seat_conf", conf},    {"conf", conf}};
    if (!cls.empty()) a.raw["cls"] = cls;
    return a;
}

Obj veh(int track, double x, double y, double w = 0.2, double h = 0.15, const std::string& cls = "car") {
    return person(track, x, y, w, h, 0.9, false, cls);
}

std::vector<Event> va_cat(std::vector<Event> a, const std::vector<Event>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

json hline(double y) { return json::array({json::array({0, y}), json::array({1, y})}); }

}  // namespace

TEST_CASE("vehicle attrs: display names, seat count and body type") {
    CHECK(brand_display("BWM") == "BMW");
    CHECK(brand_display("Mescedes") == "Mercedes-Benz");
    CHECK(brand_display("Madaz") == "Mazda");
    CHECK(brand_display("Lamorghini") == "Lamborghini");
    CHECK(brand_display("chevrolet") == "Chevrolet");
    CHECK(brand_display("LAND-ROVER") == "Land Rover");
    CHECK(brand_display("KIA") == "Kia");
    CHECK(brand_display("Mini Cooper") == "Mini");
    CHECK(brand_display(" VinFast ") == "VinFast");
    CHECK(brand_display("Toyota") == "Toyota");
    CHECK(brand_display("Tesla") == "Tesla");  // not a label of the model: as given
    CHECK(seat_count("5_seat") == std::optional<int>(5));
    CHECK(seat_count("16_seat") == std::optional<int>(16));
    CHECK(seat_count("7") == std::optional<int>(7));
    CHECK(!seat_count(""));
    CHECK(!seat_count("x_seat"));
    CHECK(!seat_count("5x"));
    CHECK(!seat_count("0_seat"));
    CHECK(body_type(5) == "car");
    CHECK(body_type(7) == "suv");
    CHECK(body_type(9) == "van");
    CHECK(body_type(16) == "van");
    CHECK(body_type(29) == "bus");
    CHECK(body_type(40) == "bus");

    auto v = VehicleAttrs::from(va_attr(1, "Mescedes", "Dark", "7_seat", 0.61));
    REQUIRE(v);
    CHECK(v->details() == json{{"brand", "Mercedes-Benz"}, {"brand_raw", "Mescedes"}, {"color", "dark"}, {"seat", "7_seat"},
                               {"seats", 7}, {"body_type", "suv"}, {"attr_conf", 0.61}});
    CHECK(v->box() == json{{"brand", "Mercedes-Benz"}, {"color", "dark"}, {"seat", "7_seat"}});
    CHECK(v->model == "car_attribute_v1");
    auto colour_only = VehicleAttrs::from(va_attr(1, "", "red", "", 0.5));
    REQUIRE(colour_only);
    CHECK(colour_only->details() == json{{"color", "red"}, {"attr_conf", 0.5}});
    CHECK(!VehicleAttrs::from(va_attr(1, "", "", "", 0.9)));  // nothing in it
    CHECK(!VehicleAttrs::from(plate_attr(1, "30A12345")));    // another kind
}

TEST_CASE("vehicle attrs store: best conf per vehicle, kept across an ID switch, forgotten after it left") {
    VehicleAttrStore s;
    s.on_boxes(T0, {veh(1, 0.5, 0.5)});
    CHECK(s.pending({"car", 1}, T0 + 100));
    CHECK(s.on_attr(va_attr(1, "Toyota", "light", "5_seat", 0.7), T0 + 100));
    CHECK(!s.pending({"car", 1}, T0 + 100));
    CHECK(!s.on_attr(va_attr(1, "Kia", "red", "5_seat", 0.5), T0 + 200));  // a worse second try: the first stays
    REQUIRE(s.find({"car", 1}));
    CHECK(s.find({"car", 1})->brand == "Toyota");
    CHECK(s.on_attr(va_attr(1, "Honda", "light", "5_seat", 0.9), T0 + 300));  // a better one replaces it
    CHECK(s.find({"car", 1})->brand == "Honda");
    // lost after T0 + 500, a new id right there 0.4 s later: the same vehicle (the tracker re-found it)
    s.on_boxes(T0 + 500, {veh(1, 0.5, 0.5)});
    s.on_boxes(T0 + 900, {veh(2, 0.52, 0.5)});
    REQUIRE(s.find({"car", 2}));
    CHECK(s.find({"car", 2})->brand == "Honda");
    CHECK(s.root({"car", 2}) == TrackKey{"car", 1});
    CHECK(!s.pending({"car", 2}, T0 + 900));
    CHECK(!s.on_attr(va_attr(2, "Ford", "blue", "7_seat", 0.4), T0 + 1000));  // its own worse try
    CHECK(s.find({"car", 2})->brand == "Honda");
    // too late (> link_s after the last frame of track 2), elsewhere, or a motorbike: another vehicle
    s.on_boxes(T0 + 3000, {veh(3, 0.53, 0.5)});
    CHECK(!s.find({"car", 3}));
    CHECK(s.pending({"car", 3}, T0 + 3000));
    s.on_boxes(T0 + 3100, {veh(4, 0.1, 0.1)});
    s.on_boxes(T0 + 3200, {veh(5, 0.1, 0.1, 0.05, 0.1, "motorbike")});
    CHECK(!s.find({"car", 4}));
    CHECK(!s.find({"motorbike", 5}));
    // an attr without cls: the most recent track with this id
    CHECK(s.on_attr(va_attr(3, "Kia", "red", "5_seat", 0.8, ""), T0 + 3300));
    REQUIRE(s.find({"car", 3}));
    CHECK(s.find({"car", 3})->brand == "Kia");
    CHECK(s.vehicles() == 2);
    // GC: a vehicle goes gc_s after the last frame of its last track
    s.on_boxes(T0 + 3300 + 31000, {});
    CHECK(!s.find({"car", 1}));
    CHECK(!s.find({"car", 2}));
    CHECK(!s.find({"car", 3}));
    CHECK(s.size() == 0);
}

TEST_CASE("vehicle attrs store: a vehicle stays while one of its tracks lives, its links point at the root") {
    VehicleAttrStore s;
    s.on_boxes(T0, {veh(1, 0.5, 0.5)});
    CHECK(s.on_attr(va_attr(1, "VinFast", "blue", "7_seat", 0.8), T0));
    long long ts = T0;
    for (int id = 2; id <= 4; ++id) {  // three ID switches, 0.5 s apart
        ts += 500;
        s.on_boxes(ts, {veh(id, 0.5, 0.5)});
    }
    for (int i = 0; i < 40; ++i) {  // track 4 stays in view, tracks 1..3 are forgotten
        ts += 1000;
        s.on_boxes(ts, {veh(4, 0.5, 0.5)});
    }
    REQUIRE(s.find({"car", 4}));
    CHECK(s.find({"car", 4})->brand == "VinFast");
    CHECK(s.root({"car", 4}) == TrackKey{"car", 1});
    CHECK(s.vehicles() == 1);
    CHECK(s.size() == 3);  // track 4, its link to the root, the vehicle
}

TEST_CASE("vehicle attrs: merged into the events of the vehicle, whatever the function") {
    std::shared_ptr<Rule> vd = mkr<VehicleDetect>("vehicle_detect", {{"polygon", full()}, {"min_duration_s", 0}}, 1);
    std::shared_ptr<Rule> intr = mkr<Intrusion>(
        "intrusion", {{"polygon", full()}, {"min_duration_s", 0}, {"classes", {"person", "car"}}}, 2);
    std::shared_ptr<Rule> lc = mkr<LineCross>(
        "line_cross", {{"create_events", true}, {"line", hline(0.5)}, {"classes", {"car"}}, {"cooldown_s", 0},
                       {"track_cooldown_s", 0}}, 3);
    CameraRules cr("3", {vd, intr, lc});
    CHECK(cr.on_attr(va_attr(1, "BWM", "dark", "5_seat", 0.8, "car", T0)).empty());
    std::vector<Event> ev;
    for (int i = 0; i < 10; ++i)  // car 1 drives down across the line; person 9 stands in the zone
        ev = va_cat(ev, cr.on_boxes(boxes_msg(T0 + 100LL * i, {veh(1, 0.5, 0.3 + 0.05 * i), person(9, 0.2, 0.8)})));
    std::set<std::string> types;
    bool person_event = false;
    for (auto& e : ev) {  // not const: a missing key reads as null
        if (e.cls == std::optional<std::string>("person")) {
            person_event = true;
            CHECK(!e.extra.contains("brand"));
            CHECK(!e.extra.contains("attr_conf"));
            continue;
        }
        types.insert(e.rule_type);
        CHECK(e.extra["brand"] == "BMW");
        CHECK(e.extra["brand_raw"] == "BWM");
        CHECK(e.extra["color"] == "dark");
        CHECK(e.extra["seat"] == "5_seat");
        CHECK(e.extra["seats"] == 5);
        CHECK(e.extra["body_type"] == "car");
        CHECK(e.extra["attr_conf"] == 0.8);
    }
    CHECK(person_event);
    CHECK(types == std::set<std::string>{"vehicle_detect", "intrusion", "line_cross"});
    // an event built elsewhere (speeding, illegal_parking...): by its track or by any of its keys
    Event speeding;
    speeding.rule_type = "speed";
    speeding.cls = "car";
    speeding.track = 1;
    speeding.extra = {{"speed_kmh", 72}};
    cr.add_vehicle_attrs(speeding);
    CHECK(speeding.extra["speed_kmh"] == 72);
    CHECK(speeding.extra["brand"] == "BMW");
    Event parking;
    parking.keys = {TrackKey{"car", 1}};
    cr.add_vehicle_attrs(parking);
    CHECK(parking.extra["color"] == "dark");
    Event scene;  // no object (crowd, parking occupancy...)
    cr.add_vehicle_attrs(scene);
    CHECK(scene.extra.empty());
}

TEST_CASE("vehicle attrs: plate events and every LiveView box of the vehicle (plate rule links)") {
    std::shared_ptr<PlateRecognition> pr =
        mkr<PlateRecognition>("plate_recognition", {{"alert_on", "all"}}, 1, std::make_shared<RuleContext>());
    CameraRules cr("3", {pr});
    // one vehicle, two class tracks (the detector flips car <-> motorbike): linked by the plate rule
    Obj c = obj_at(0.4, 0.4, 0.2, 0.2, "car", 0.9, 7), m = obj_at(0.4, 0.4, 0.2, 0.2, "motorbike", 0.9, 8);
    cr.on_boxes(boxes_msg(T0, {c, m}));
    CHECK(pr->root({"motorbike", 8}) == pr->root({"car", 7}));
    CHECK(cr.on_attr(va_attr(7, "Madaz", "red", "7_seat", 0.66, "car", T0 + 10)).empty());
    auto ev = cr.on_attr(plate_attr(8, "30A12345", 0.9, "motorbike", T0 + 20));  // decided at once
    ev = va_cat(ev, cr.on_boxes(boxes_msg(T0 + 100, {c, m})));                  // its event with the next frame
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].extra["plate"] == "30A12345");
    CHECK(ev[0].extra["brand"] == "Mazda");
    CHECK(ev[0].extra["color"] == "red");
    CHECK(ev[0].extra["body_type"] == "suv");
    auto p = LiveView(0.0, 0.0).build(boxes_msg(T0 + 150, {c, m}), &cr, 1.0);
    REQUIRE(p);
    REQUIRE((*p)["bounding_boxes"].size() == 2);
    for (const auto& b : (*p)["bounding_boxes"])
        CHECK(b.value("attrs", json()) == json{{"brand", "Mazda"}, {"color", "red"}, {"seat", "7_seat"}});
}

TEST_CASE("liveview: vehicle attrs once known, pending while a young car may still get them") {
    std::shared_ptr<Rule> vd = mkr<VehicleDetect>("vehicle_detect", {{"polygon", full()}}, 1);
    CameraRules cr("3", {vd});
    cr.attrs_expected = true;  // Core::apply: a vehicle:attr model in the camera's plan
    LiveView lv(0.0, 0.0);
    Obj c = veh(5, 0.5, 0.5), bike = veh(6, 0.2, 0.2, 0.05, 0.1, "motorbike");
    std::optional<json> last;
    auto attrs = [&](long long ts, const std::vector<Obj>& objs) {
        cr.on_boxes(boxes_msg(ts, objs));
        last = lv.build(boxes_msg(ts, objs), &cr, static_cast<double>(ts) / 1000.0);
        REQUIRE(last);
        std::map<int, json> out;
        for (const auto& b : (*last)["bounding_boxes"]) out[b["track_id"].get<int>()] = b.contains("attrs") ? b["attrs"] : json();
        return out;
    };
    auto b0 = attrs(T0, {c, bike});
    CHECK(b0[5] == json{{"pending", true}});
    CHECK(b0[6].is_null());  // motorbikes: the model reads cars only
    cr.on_attr(va_attr(5, "chevrolet", "golden", "16_seat", 0.9, "car", T0 + 50));
    auto b1 = attrs(T0 + 100, {c, bike});
    CHECK(b1[5] == json{{"brand", "Chevrolet"}, {"color", "golden"}, {"seat", "16_seat"}});
    const std::string s = liveview_dumps(*last);
    const size_t at = s.find(R"("attrs":{"brand":"Chevrolet","color":"golden","seat":"16_seat"}})");
    CHECK(at != std::string::npos);
    CHECK(s.find(R"("track_id":5,"rules":)") < at);  // after "rules": the last key of the box
    CHECK(json::parse(s) == *last);
    // a car without attributes after pending_s: nothing (the plugin sends its detector class)
    Obj late = veh(7, 0.8, 0.8, 0.1, 0.1);
    CHECK(attrs(T0 + 200, {late})[7] == json{{"pending", true}});
    CHECK(attrs(T0 + 200 + 4100, {late})[7].is_null());
    // a camera without an attribute model: never pending
    CameraRules plain("3", {vd});
    plain.on_boxes(boxes_msg(T0, {c}));
    CHECK(plain.box_attrs(c).is_null());
}

TEST_CASE("vehicle:attr: an optional capability of every function on cars, planned only with its model") {
    auto opt = [](const char* type, const json& cfg) { return rule_optional({{"type", type}, {"config", cfg}}); };
    const std::vector<std::string> A{"vehicle:attr"};
    for (const char* ty : {"vehicle_detect", "illegal_parking", "plate_recognition", "vehicle_access", "speed"})
        CHECK(opt(ty, json::object()) == A);
    CHECK(opt("intrusion", json::object()).empty());  // persons
    CHECK(opt("intrusion", {{"classes", {"person", "car"}}}) == A);
    CHECK(opt("line_cross", {{"classes", {"truck"}}}) == A);  // an old config's truck is a car
    CHECK(opt("loitering", {{"classes", {"car"}}}) == A);
    CHECK(opt("plate_recognition", {{"classes", {"motorbike"}}}).empty());  // the model reads cars only
    CHECK(opt("parking_occupancy", json::object()).empty());               // a count of the scene, no vehicle event
    CHECK(opt("face_recognition", json::object()).empty());
    CHECK(opt("nope", json::object()).empty());

    const json det = {{"id", "vehicle_det"}, {"type", "yolo_det"}, {"stage", "frame"}, {"files", {{"8", "v.cix"}}},
                      {"classes", {"car", "motorbike"}}, {"provides", {"detect:car", "detect:motorbike"}}};
    const json person_det = {{"id", "coco6_det"}, {"type", "yolo_det"}, {"stage", "frame"}, {"files", {{"8", "p.cix"}}},
                             {"classes", {"person"}}, {"provides", {"detect:person"}}};
    const json attr = {{"id", "car_attribute_v1"}, {"type", "vehicle_attr"}, {"stage", "crop"}, {"runtime", "cpu"}, {"threads", 2},
                       {"crop_of", {"car"}}, {"files", {{"1", "car_attribute_v1.onnx"}}}, {"provides", {"vehicle:attr"}}};
    auto with = plan_camera({{"id", 1}}, {json{{"id", 5}, {"type", "vehicle_detect"}, {"config", {{"polygon", full()}}}}},
                            {det, person_det, attr});
    CHECK(with.crop_models == std::vector<std::string>{"car_attribute_v1"});
    CHECK(with.missing.empty());
    auto people = plan_camera({{"id", 1}}, {json{{"id", 6}, {"type", "intrusion"}, {"config", {{"polygon", full()}}}}},
                              {det, person_det, attr});
    CHECK(people.crop_models.empty());
    auto none = plan_camera({{"id", 1}}, {json{{"id", 5}, {"type", "vehicle_detect"}, {"config", {{"polygon", full()}}}}},
                            {det, person_det});
    CHECK(none.crop_models.empty());
    CHECK(none.missing.empty());  // optional: no model = no attributes, not a missing capability
    CHECK(model_command(attr, "/m")["runtime"] == "cpu");  // the engine runs it on the CPU (ONNX Runtime)
    CHECK(model_command(attr, "/m")["threads"] == 2);
    CHECK(!model_command(det, "/m").contains("runtime"));
}
